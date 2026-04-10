"""
post_processor.py  —  Temporal filtering, HSV validation, CSV logging, video recording.

Ported from Fire_detection_v6.py and adapted for the multi-camera SHM pipeline.

What this does (matching your original logic exactly):
  1. HSV saturation + hue check on fire detections  (is_actual_fire)
     Smoke detections skip this check — same as your original code.
  2. Temporal filter: detection must persist for DETECTION_DELAY seconds
     with MAX_MISSES tolerance before triggering an alert.
  3. Once confirmed: starts recording a .mp4 clip + writes CSV row.
  4. Recording stops after NOTIFICATION_TIMEOUT seconds of no detection.
  5. Full latency logging per detection.

Plug into InferenceWorker:

    post = PostProcessor(camera_ids=[0, 1, 2])
    worker = InferenceWorker(
        ...
        on_detections = post.on_detections,
    )
    # Pass frames into post_processor too so HSV check has pixel data:
    # (handled automatically via on_detections — frames are in InferenceResult)
"""

import csv
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np

from inference_worker import Detection, InferenceResult

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  Configuration  (mirrors your Fire_detection_v6.py constants)
# ══════════════════════════════════════════════════════════════════

CONFIDENCE_THRESHOLD_FIRE  = 0.7
CONFIDENCE_THRESHOLD_SMOKE = 0.7
SATURATION_THRESHOLD       = 105     # HSV saturation min for real fire
DETECTION_DELAY            = 1.0    # seconds of sustained detection before alert
MAX_MISSES                 = 4      # consecutive missed frames before resetting timer
NOTIFICATION_TIMEOUT       = 3.0    # seconds of no detection before stopping recording
RECORDER_FPS               = 3.0    # matches your target_fps in cameras.json
FRAME_WIDTH                = 640
FRAME_HEIGHT               = 640
ANALYTICAL_MODEL_NAME      = "FIRE SMOKE DETECTION"


# ══════════════════════════════════════════════════════════════════
#  HSV fire validation  (direct port from Fire_detection_v6.py)
# ══════════════════════════════════════════════════════════════════

def is_actual_fire(frame_rgb: np.ndarray, bbox: List[float],
                   saturation_threshold: int = SATURATION_THRESHOLD) -> bool:
    """
    Checks if the detected bbox region has enough color saturation
    and correct hue to be real fire (not glare or white light).

    frame_rgb: (H, W, 3) uint8 RGB — as stored in SHM.
    bbox:      [x1, y1, x2, y2] in pixel coordinates.
    """
    x1, y1, x2, y2 = map(int, bbox)
    h, w = frame_rgb.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    roi = frame_rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return False

    # SHM frames are RGB — convert to BGR for OpenCV, then to HSV
    roi_bgr = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
    hsv_roi  = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # Saturation check — rejects white glare
    mean_saturation = np.mean(hsv_roi[:, :, 1])
    if mean_saturation < saturation_threshold:
        return False

    # Hue check — must be red or orange range
    median_hue = np.median(hsv_roi[:, :, 0])
    is_red_or_orange = (0 <= median_hue <= 25) or (165 <= median_hue <= 180)
    if not is_red_or_orange:
        return False

    return True


# ══════════════════════════════════════════════════════════════════
#  Per-camera state
# ══════════════════════════════════════════════════════════════════

@dataclass
class _CameraEventState:
    camera_id: int

    # Temporal filter state
    potential_detection_start: Optional[float] = None
    miss_count:                int   = 0
    detection_found_last:      bool  = False

    # Recording state
    detection_triggered:  bool  = False
    last_detection_time:  float = 0.0
    video_writer:         Optional[cv2.VideoWriter] = None
    output_path:          str   = ""
    event_start_time:     str   = ""

    # Latency tracking
    total_detections:     int   = 0
    total_frames_seen:    int   = 0
    latency_sum_ms:       float = 0.0
    latency_min_ms:       float = float("inf")
    latency_max_ms:       float = 0.0


# ══════════════════════════════════════════════════════════════════
#  CSV helpers  (ported from Fire_detection_v6.py)
# ══════════════════════════════════════════════════════════════════

def _init_csv(csv_path: str):
    """Create CSV with header if it doesn't exist."""
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "camera_id", "event_start", "event_end",
                "video_path", "analytical_model",
                "avg_latency_ms", "min_latency_ms", "max_latency_ms",
            ])


def _write_csv_event_start(csv_path: str, state: _CameraEventState):
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            f"CAM-{state.camera_id:03d}",
            state.event_start_time,
            "In Progress",
            state.output_path,
            ANALYTICAL_MODEL_NAME,
            "", "", "",
        ])


def _update_csv_event_end(csv_path: str, output_path: str,
                           end_time: str, avg_lat: float,
                           min_lat: float, max_lat: float):
    """Update the matching row's event_end and latency columns."""
    try:
        with open(csv_path, "r", newline="") as f:
            lines = list(csv.reader(f))
        if len(lines) <= 1:
            return
        header = lines[0]
        path_col  = header.index("video_path")
        end_col   = header.index("event_end")
        avg_col   = header.index("avg_latency_ms")
        min_col   = header.index("min_latency_ms")
        max_col   = header.index("max_latency_ms")

        for i in range(len(lines) - 1, 0, -1):
            if len(lines[i]) > path_col and lines[i][path_col] == output_path:
                lines[i][end_col]  = end_time
                lines[i][avg_col]  = f"{avg_lat:.1f}"
                lines[i][min_col]  = f"{min_lat:.1f}"
                lines[i][max_col]  = f"{max_lat:.1f}"
                break

        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows(lines)

    except Exception as exc:
        logger.error("CSV update error: %s", exc)


# ══════════════════════════════════════════════════════════════════
#  PostProcessor
# ══════════════════════════════════════════════════════════════════

class PostProcessor:
    """
    Receives InferenceResult from InferenceWorker, applies:
      - HSV fire validation
      - Temporal filter (DETECTION_DELAY + MAX_MISSES tolerance)
      - Video clip recording per camera
      - CSV event logging
      - Per-camera latency stats

    Usage:
        post = PostProcessor(
            camera_ids  = [0, 1, 2],
            output_folder = "Fire_Logs",
        )
        worker = InferenceWorker(..., on_detections=post.on_detections)
        worker.start()
        worker.run()
        post.shutdown()    # flushes any open recordings
    """

    def __init__(
        self,
        camera_ids:     List[int],
        output_folder:  str   = "Fire_Logs",
        detection_delay: float = DETECTION_DELAY,
        max_misses:      int   = MAX_MISSES,
        notif_timeout:   float = NOTIFICATION_TIMEOUT,
        saturation_thr:  int   = SATURATION_THRESHOLD,
        conf_fire:       float = CONFIDENCE_THRESHOLD_FIRE,
        conf_smoke:      float = CONFIDENCE_THRESHOLD_SMOKE,
    ):
        self._output_folder   = output_folder
        self._detection_delay = detection_delay
        self._max_misses      = max_misses
        self._notif_timeout   = notif_timeout
        self._sat_thr         = saturation_thr
        self._conf_fire       = conf_fire
        self._conf_smoke      = conf_smoke

        os.makedirs(output_folder, exist_ok=True)
        self._csv_path = os.path.join(output_folder, "fire_log.csv")
        _init_csv(self._csv_path)

        # Per-camera state
        self._states: Dict[int, _CameraEventState] = {
            cid: _CameraEventState(camera_id=cid)
            for cid in camera_ids
        }

        logger.info(
            "PostProcessor ready | cameras=%s | output='%s' | "
            "delay=%.1fs | max_misses=%d | notif_timeout=%.1fs",
            camera_ids, output_folder,
            detection_delay, max_misses, notif_timeout,
        )

    # ── Main callback ─────────────────────────────────────────────

    def on_detections(self, result: InferenceResult):
        """
        Called by InferenceWorker after every inference batch.
        result.detections contains all raw detections across all frames in the batch.
        result._frames contains the FrameResult list (needed for HSV check).
        """
        now_us  = int(time.time() * 1_000_000)
        now_s   = time.monotonic()

        # Build a lookup: camera_id → (detections, frame_pixels)
        # so we can process each camera independently
        cam_detections: Dict[int, List[Detection]] = {}
        cam_frames:     Dict[int, np.ndarray]       = {}

        # Group detections by camera
        for det in result.detections:
            cam_detections.setdefault(det.camera_id, []).append(det)

        # Group frames by camera (stored in result by inference worker)
        if hasattr(result, "_batch_frames"):
            for fr in result._batch_frames:
                cam_frames[fr.camera_id] = fr.frame

        # Process cameras that had frames this batch
        seen_cameras = set(cam_detections.keys()) | set(cam_frames.keys())

        for cam_id in seen_cameras:
            if cam_id not in self._states:
                continue

            state    = self._states[cam_id]
            dets     = cam_detections.get(cam_id, [])
            frame_np = cam_frames.get(cam_id)

            state.total_frames_seen += 1

            # ── Step 1: Validate each detection ──────────────────
            valid_dets = []
            for det in dets:
                if det.class_name.lower() == "fire":
                    if det.confidence < self._conf_fire:
                        continue
                    # HSV check — needs frame pixels
                    if frame_np is not None:
                        if not is_actual_fire(frame_np, det.bbox_xyxy, self._sat_thr):
                            logger.debug(
                                "Camera %d: fire bbox rejected by HSV check "
                                "(glare/light) conf=%.2f",
                                cam_id, det.confidence,
                            )
                            continue
                    valid_dets.append(det)

                elif det.class_name.lower() == "smoke":
                    if det.confidence < self._conf_smoke:
                        continue
                    valid_dets.append(det)   # smoke skips HSV check

            detection_found = len(valid_dets) > 0

            # ── Step 2: Latency tracking ──────────────────────────
            if detection_found and valid_dets:
                best = max(valid_dets, key=lambda d: d.confidence)
                lat_ms = (now_us - best.capture_ts_us) / 1000.0
                state.total_detections  += 1
                state.latency_sum_ms    += lat_ms
                state.latency_min_ms     = min(state.latency_min_ms, lat_ms)
                state.latency_max_ms     = max(state.latency_max_ms, lat_ms)

                avg_lat = state.latency_sum_ms / state.total_detections
                logger.info(
                    "Camera %3d | %-5s | conf=%.2f | lat=%.0f ms "
                    "(avg=%.0f min=%.0f max=%.0f) | infer=%.1f ms",
                    cam_id,
                    best.class_name.upper(),
                    best.confidence,
                    lat_ms,
                    avg_lat,
                    state.latency_min_ms,
                    state.latency_max_ms,
                    result.inference_ms,
                )

            # ── Step 3: Temporal filter ───────────────────────────
            # Mirrors your original logic exactly:
            #   detection found  → reset miss_count, start timer if not started
            #   no detection     → increment miss_count, reset if >= MAX_MISSES
            if detection_found:
                state.miss_count = 0
                if state.potential_detection_start is None:
                    state.potential_detection_start = now_s
                    logger.debug("Camera %d: potential detection started", cam_id)
            else:
                if state.potential_detection_start is not None:
                    state.miss_count += 1
                    if state.miss_count >= self._max_misses:
                        logger.debug(
                            "Camera %d: detection lost after %d misses — timer reset",
                            cam_id, state.miss_count,
                        )
                        state.potential_detection_start = None
                        state.miss_count = 0

            # ── Step 4: Confirmed event check ─────────────────────
            confirmed = (
                state.potential_detection_start is not None and
                (now_s - state.potential_detection_start) >= self._detection_delay
            )

            if confirmed:
                state.detection_triggered = True
                state.last_detection_time = now_s

                # Start recording if not already
                if state.video_writer is None and frame_np is not None:
                    self._start_recording(state, frame_np)

            # ── Step 5: Write frame to recording ─────────────────
            if state.video_writer is not None and frame_np is not None:
                # Draw boxes on frame for recording
                annotated = self._draw_detections(frame_np.copy(), valid_dets)
                if state.detection_triggered:
                    cv2.putText(
                        annotated, "FIRE/SMOKE DETECTED!!!",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2, cv2.LINE_AA,
                    )
                # Convert RGB → BGR for VideoWriter
                state.video_writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

            # ── Step 6: Recording timeout ─────────────────────────
            if state.detection_triggered:
                elapsed = now_s - state.last_detection_time
                if elapsed > self._notif_timeout:
                    self._stop_recording(state)

        # Process cameras that had NO frames this batch (keep timeout logic running)
        for cam_id, state in self._states.items():
            if cam_id in seen_cameras:
                continue
            if state.detection_triggered:
                elapsed = now_s - state.last_detection_time
                if elapsed > self._notif_timeout:
                    self._stop_recording(state)

    # ── Recording helpers ─────────────────────────────────────────

    def _start_recording(self, state: _CameraEventState, frame_np: np.ndarray):
        timestamp   = time.strftime("%Y%m%d_%H%M%S")
        filename    = f"cam{state.camera_id:03d}_detection_{timestamp}.mp4"
        output_path = os.path.join(self._output_folder, filename)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        state.video_writer = cv2.VideoWriter(
            output_path, fourcc, RECORDER_FPS, (FRAME_WIDTH, FRAME_HEIGHT)
        )
        state.output_path      = output_path
        state.event_start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        logger.info("Camera %d: 🎥 RECORDING STARTED → %s", state.camera_id, filename)
        _write_csv_event_start(self._csv_path, state)

    def _stop_recording(self, state: _CameraEventState):
        state.detection_triggered = False

        if state.video_writer is not None:
            end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            avg_lat  = (state.latency_sum_ms / state.total_detections
                        if state.total_detections else 0.0)

            _update_csv_event_end(
                self._csv_path,
                state.output_path,
                end_time,
                avg_lat,
                state.latency_min_ms if state.latency_min_ms != float("inf") else 0.0,
                state.latency_max_ms,
            )
            state.video_writer.release()
            state.video_writer = None
            logger.info(
                "Camera %d: 💾 Clip saved → %s",
                state.camera_id,
                os.path.basename(state.output_path),
            )

    def _draw_detections(
        self, frame: np.ndarray, dets: List[Detection]
    ) -> np.ndarray:
        """Draw bounding boxes on frame (RGB input, RGB output)."""
        for det in dets:
            x1, y1, x2, y2 = map(int, det.bbox_xyxy)
            # RGB colors: fire=red, smoke=cyan
            color = (255, 0, 0) if det.class_name.lower() == "fire" else (0, 225, 225)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 10, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame

    # ── Shutdown ──────────────────────────────────────────────────

    def shutdown(self):
        """Call after worker.run() returns to flush all open recordings."""
        for state in self._states.values():
            if state.video_writer is not None:
                self._stop_recording(state)

        # Final per-camera latency report
        logger.info("=" * 60)
        logger.info("PostProcessor final latency report:")
        for cam_id, state in sorted(self._states.items()):
            if state.total_detections > 0:
                avg = state.latency_sum_ms / state.total_detections
                logger.info(
                    "  Camera %3d | detections=%-5d | "
                    "lat avg=%.0f ms  min=%.0f ms  max=%.0f ms",
                    cam_id,
                    state.total_detections,
                    avg,
                    state.latency_min_ms,
                    state.latency_max_ms,
                )
            else:
                logger.info("  Camera %3d | no detections", cam_id)
        logger.info("=" * 60)
        logger.info("PostProcessor shut down")