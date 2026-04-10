"""
inference_worker.py  —  TensorRT inference worker for fire/smoke detection.

Sits between the SHM reader and the alerting/post-processing layer.

Pipeline per iteration:
    collect_batch()          — grab up to batch_size frames from SHM
    preprocess()             — numpy (N,H,W,C) uint8 → GPU tensor (N,C,H,W) float16
    model.predict()          — Ultralytics TensorRT engine inference
    postprocess()            — parse detections, filter by confidence
    on_detections callback   — your alerting / database write hook

Usage:
    worker = InferenceWorker(
        engine_path  = "fire_model.engine",
        shm_name     = "/fire_detection_shm",
        camera_ids   = list(range(20)),
        batch_size   = 8,
        on_detections = my_alert_callback,
    )
    worker.run()   # blocks — call in a thread or just run as main loop
"""

import logging
import time
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from ultralytics import YOLO

from shm_reader import FrameBatch, FrameResult, ShmReader

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  Detection result dataclass
# ══════════════════════════════════════════════════════════════════

@dataclass
class Detection:
    camera_id:      int
    class_id:       int
    class_name:     str
    confidence:     float
    bbox_xyxy:      List[float]     # [x1, y1, x2, y2] in pixels (640x640 space)
    capture_ts_us:  int             # original capture timestamp from C++ producer


@dataclass
class InferenceResult:
    """All detections from one batch inference call."""
    detections:     List[Detection] = field(default_factory=list)
    batch_size:     int  = 0
    inference_ms:   float = 0.0     # how long TensorRT took
    preprocess_ms:  float = 0.0     # numpy → GPU tensor
    total_ms:       float = 0.0     # full cycle including SHM read

    @property
    def has_fire(self) -> bool:
        return any(d.class_name.lower() in ("fire", "smoke") for d in self.detections)


# ══════════════════════════════════════════════════════════════════
#  InferenceWorker
# ══════════════════════════════════════════════════════════════════

class InferenceWorker:
    """
    Continuously reads batches from SHM and runs TensorRT fire/smoke detection.

    Args:
        engine_path:      Path to your exported .engine file
        shm_name:         POSIX SHM name (must match C++ producer config)
        camera_ids:       Which camera slots to monitor
        batch_size:       Frames per inference call (must match export batch size)
        confidence:       Minimum detection confidence to report (0.0 - 1.0)
        batch_timeout_ms: How long to wait for a full batch before inferring anyway
        on_detections:    Callback called with InferenceResult after each inference.
                          Called from the inference thread — keep it fast or hand off.
        device:           GPU device index (default 0)
    """

    def __init__(
        self,
        engine_path:       str,
        shm_name:          str,
        camera_ids:        List[int],
        batch_size:        int   = 8,
        confidence:        float = 0.35,
        batch_timeout_ms:  float = 400.0,
        on_detections:     Optional[Callable[[InferenceResult], None]] = None,
        device:            int   = 0,
    ):
        self._engine_path      = engine_path
        self._shm_name         = shm_name
        self._camera_ids       = camera_ids
        self._batch_size       = batch_size
        self._confidence       = confidence
        self._batch_timeout_ms = batch_timeout_ms
        self._on_detections    = on_detections
        self._device           = device

        self._model:  Optional[YOLO]      = None
        self._reader: Optional[ShmReader] = None
        self._stop_event = threading.Event()

        # Stats
        self._total_batches    = 0
        self._total_frames     = 0
        self._total_detections = 0
        self._start_time       = 0.0

    # ── Lifecycle ─────────────────────────────────────────────────

    def start(self):
        """Load model + open SHM. Call before run()."""

        # ── Load TensorRT engine ──────────────────────────────────
        logger.info("Loading TensorRT engine: %s", self._engine_path)
        t0 = time.monotonic()

        self._model = YOLO(self._engine_path, task="detect")

        load_ms = (time.monotonic() - t0) * 1000
        logger.info("TensorRT engine loaded in %.0f ms", load_ms)

        # ── Warm up the engine ────────────────────────────────────
        # First inference is always slow (CUDA context init, kernel compilation).
        # Run a dummy batch so real detections aren't delayed.
        logger.info("Warming up TensorRT engine (batch_size=%d)...", self._batch_size)
        dummy = np.zeros(
            (self._batch_size, 640, 640, 3), dtype=np.uint8
        )
        self._run_inference(dummy)
        logger.info("Warmup complete")

        # ── Open SHM reader ───────────────────────────────────────
        self._reader = ShmReader(
            shm_name           = self._shm_name,
            camera_ids         = self._camera_ids,
            batch_size         = self._batch_size,
            stale_threshold_ms = 1500.0,
            max_miss_count     = 5,
        )

        if not self._reader.open():
            raise RuntimeError(f"Failed to open SHM '{self._shm_name}'")

        self._start_time = time.monotonic()
        logger.info(
            "InferenceWorker ready | engine=%s | cameras=%d | batch=%d | conf=%.2f",
            self._engine_path, len(self._camera_ids), self._batch_size, self._confidence,
        )

    def stop(self):
        """Signal the run loop to exit."""
        self._stop_event.set()

    def run(self):
        """
        Main loop — blocks until stop() is called or KeyboardInterrupt.
        Call start() first.
        """
        assert self._model  is not None, "Call start() before run()"
        assert self._reader is not None, "Call start() before run()"

        logger.info("InferenceWorker running — Ctrl+C or stop() to exit")

        stats_interval = 30.0   # log throughput stats every 30 seconds
        last_stats     = time.monotonic()

        try:
            while not self._stop_event.is_set():
                cycle_start = time.monotonic()

                # ── Collect a batch from SHM ──────────────────────
                batch = self._reader.collect_batch(
                    timeout_ms = self._batch_timeout_ms,
                    min_frames = 1,
                )

                if batch is None:
                    # All cameras stale — brief pause, then retry
                    logger.debug("No frames available — all cameras stale")
                    time.sleep(0.05)
                    continue

                # ── Run inference ─────────────────────────────────
                frames_np = batch.as_numpy_batch()   # (N, 640, 640, 3) uint8

                t_pre  = time.monotonic()
                result = self._run_inference(frames_np)
                t_post = time.monotonic()

                # Attach camera metadata to detections
                result = self._attach_camera_info(result, batch, frames_np)
                result.total_ms = (t_post - cycle_start) * 1000

                # Pass original FrameResult list so post-processor
                # has frame pixels for HSV fire validation
                result._batch_frames = batch.frames

                # Update stats
                self._total_batches    += 1
                self._total_frames     += batch.size
                self._total_detections += len(result.detections)

                # ── Fire callback ─────────────────────────────────
                if self._on_detections is not None:
                    try:
                        self._on_detections(result)
                    except Exception as exc:
                        logger.error("on_detections callback raised: %s", exc)

                # ── Periodic stats log ────────────────────────────
                now = time.monotonic()
                if now - last_stats >= stats_interval:
                    self._log_stats()
                    self._reader.log_summary()
                    last_stats = now

        except KeyboardInterrupt:
            logger.info("InferenceWorker interrupted")
        finally:
            self._log_stats()
            if self._reader:
                self._reader.close()
            logger.info("InferenceWorker stopped")

    # ── Inference ─────────────────────────────────────────────────

    def _run_inference(self, frames_np: np.ndarray) -> "InferenceResult":
        """
        Run TensorRT inference on a batch of frames.

        frames_np: (N, 640, 640, 3) uint8 numpy array — RGB, already correct size.

        Ultralytics handles:
          - numpy array input directly
          - CHW conversion internally
          - FP16 cast (since engine was exported with half=True)
          - NMS

        Returns InferenceResult with raw detections (camera_id not yet assigned).
        """
        result = InferenceResult(batch_size=len(frames_np))

        t0 = time.monotonic()

        # Pass list of numpy arrays — Ultralytics handles batching internally
        frames_list = [frames_np[i] for i in range(len(frames_np))]

        preds = self._model.predict(
            source    = frames_list,
            imgsz     = 640,
            conf      = self._confidence,
            device    = self._device,
            verbose   = False,      # suppress per-frame logging
            stream    = False,
        )

        result.inference_ms = (time.monotonic() - t0) * 1000

        # preds is a list of Results objects, one per frame in the batch
        # We store them temporarily — camera_id assigned in _attach_camera_info
        result._raw_preds = preds   # type: ignore[attr-defined]

        return result

    def _attach_camera_info(
        self,
        result: "InferenceResult",
        batch:  FrameBatch,
        frames_np: np.ndarray,
    ) -> "InferenceResult":
        """
        Parse Ultralytics Results objects and attach camera_id + timestamps.
        """
        preds = result._raw_preds  # type: ignore[attr-defined]

        for frame_idx, (pred, frame_result) in enumerate(zip(preds, batch.frames)):
            boxes = pred.boxes

            if boxes is None or len(boxes) == 0:
                continue

            # boxes.xyxy  : tensor (M, 4) — x1,y1,x2,y2
            # boxes.conf  : tensor (M,)
            # boxes.cls   : tensor (M,)
            xyxy  = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss  = boxes.cls.cpu().numpy().astype(int)
            names = pred.names   # dict: {0: 'fire', 1: 'smoke', ...}

            for bbox, conf, cls_id in zip(xyxy, confs, clss):
                detection = Detection(
                    camera_id     = frame_result.camera_id,
                    class_id      = int(cls_id),
                    class_name    = names.get(int(cls_id), f"class_{cls_id}"),
                    confidence    = float(conf),
                    bbox_xyxy     = bbox.tolist(),
                    capture_ts_us = frame_result.capture_ts_us,
                )
                result.detections.append(detection)

        # Clean up raw preds to save memory
        del result._raw_preds  # type: ignore[attr-defined]

        return result

    # ── Stats ─────────────────────────────────────────────────────

    def _log_stats(self):
        elapsed = time.monotonic() - self._start_time
        fps = self._total_frames / elapsed if elapsed > 0 else 0.0
        logger.info(
            "Stats | batches=%d | frames=%d | detections=%d | "
            "throughput=%.1f fps | uptime=%.0f s",
            self._total_batches,
            self._total_frames,
            self._total_detections,
            fps,
            elapsed,
        )

    def get_stats(self) -> dict:
        elapsed = time.monotonic() - self._start_time
        return {
            "total_batches":    self._total_batches,
            "total_frames":     self._total_frames,
            "total_detections": self._total_detections,
            "uptime_s":         round(elapsed, 1),
            "fps":              round(self._total_frames / elapsed, 2) if elapsed > 0 else 0,
        }