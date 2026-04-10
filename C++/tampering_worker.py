"""
tampering_worker.py  —  Camera tampering detection reading from SHM.

Ported from camera_temp_modular.py and adapted for the multi-camera SHM pipeline.

Key difference from fire detection:
  - Tampering is STATEFUL — each camera needs its own reference frame for optical flow.
  - ResNet18 processes ONE frame at a time (not batched like YOLO).
  - Both AI (ResNet18) and optical flow run per camera independently.

Architecture:
  - One TamperingWorker instance manages ALL assigned cameras.
  - Internally maintains a _CamTamperState per camera (reference image, optical flow points).
  - Polls SHM in a loop, processes each camera's latest frame independently.
  - Confirmed tampering → starts .mp4 recording + writes CSV row.

Usage:
    worker = TamperingWorker(
        model_path    = "model/resnet_tamper_model_v1.pth",
        shm_name      = "/fire_detection_shm",
        camera_ids    = list(range(59)),
        output_folder = "Tamper_Logs",
    )
    worker.start()
    worker.run()   # blocks — run in a thread
"""

import csv
import logging
import os
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models

from shm_reader import ShmReader

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
#  Constants  — matching camera_temp_modular.py defaults
# ══════════════════════════════════════════════════════════════════

AI_CONFIDENCE_THRESHOLD  = 0.95
POINT_MOVE_THRESHOLD     = 30
MOVE_PERCENT_THRESHOLD   = 0.93

FEATURE_PARAMS = dict(maxCorners=500, qualityLevel=0.2, minDistance=20, blockSize=7)
LK_PARAMS = dict(
    winSize  = (21, 21),
    maxLevel = 3,
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
)

WAIT_TIME                 = 6.0
REF_UPDATE_INTERVAL       = 30.0
TAMPER_CONFIRMATION_DELAY = 3.0
NOTIF_TIMEOUT             = 5.0

PROC_WIDTH  = 640
PROC_HEIGHT = 640
RECORDER_FPS = 3.0


# ══════════════════════════════════════════════════════════════════
#  Per-camera state
# ══════════════════════════════════════════════════════════════════

@dataclass
class _CamTamperState:
    camera_id: int

    reference_img:              Optional[np.ndarray] = None
    p0_ref:                     Optional[np.ndarray] = None
    moved_points_for_tamper:    int   = 5
    first_ref_timer:            float = field(default_factory=time.monotonic)
    last_ref_update_time:       Optional[float] = None
    optical_flow_tamper_active: bool  = False
    optical_flow_tamper_start:  Optional[float] = None

    current_tamper_start:       Optional[float] = None

    is_recording:    bool  = False
    video_writer:    Optional[cv2.VideoWriter] = None
    output_path:     str   = ""
    event_start_dt:  Optional[datetime] = None
    last_detect_time: float = 0.0

    total_tamper_events: int = 0


# ══════════════════════════════════════════════════════════════════
#  ResNet18 helpers
# ══════════════════════════════════════════════════════════════════

def _load_resnet(model_path: str, device: str):
    logger.info("Loading ResNet18 tampering model: %s", model_path)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    logger.info("ResNet18 loaded on %s", device)
    return model, transform, ["Normal", "Tampered"]


def _ai_predict(frame_bgr, model, transform, labels, device, threshold=AI_CONFIDENCE_THRESHOLD):
    tensor = transform(frame_bgr).unsqueeze(0).to(device)
    with torch.no_grad():
        probs    = torch.nn.functional.softmax(model(tensor), dim=1)
        conf, pred = torch.max(probs, 1)
        conf_val = conf.item()
        label    = labels[pred.item()]
    if label == "Tampered" and conf_val >= threshold:
        return "Tampered", conf_val
    return "Normal", conf_val


# ══════════════════════════════════════════════════════════════════
#  Optical flow helpers
# ══════════════════════════════════════════════════════════════════

def _set_reference(state: _CamTamperState, gray: np.ndarray, ignore_regions: List[Tuple]):
    state.reference_img = gray.copy()
    mask = np.full((PROC_HEIGHT, PROC_WIDTH), 255, dtype=np.uint8)
    for (x1, y1, x2, y2) in ignore_regions:
        mask[max(0,y1):min(PROC_HEIGHT,y2), max(0,x1):min(PROC_WIDTH,x2)] = 0
    state.p0_ref = cv2.goodFeaturesToTrack(gray, mask=mask, **FEATURE_PARAMS)
    if state.p0_ref is not None:
        state.moved_points_for_tamper = int(len(state.p0_ref) * MOVE_PERCENT_THRESHOLD)
        logger.debug("Camera %d: reference set | %d features | threshold=%d points",
                     state.camera_id, len(state.p0_ref), state.moved_points_for_tamper)
    else:
        state.moved_points_for_tamper = 5
        logger.warning("Camera %d: no features found in reference frame", state.camera_id)
    state.last_ref_update_time = time.monotonic()


def _optical_flow(state: _CamTamperState, gray: np.ndarray) -> Tuple[int, int]:
    if state.reference_img is None or state.p0_ref is None:
        return 0, 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(state.reference_img, gray, state.p0_ref, None, **LK_PARAMS)
    if p1 is None or st is None:
        return 0, 0
    good_new = p1[st.flatten() == 1]
    good_old = state.p0_ref[st.flatten() == 1]
    moved = sum(
        1 for n, o in zip(good_new, good_old)
        if np.linalg.norm(n.ravel() - o.ravel()) > POINT_MOVE_THRESHOLD
    )
    return moved, len(good_new)


# ══════════════════════════════════════════════════════════════════
#  CSV helpers
# ══════════════════════════════════════════════════════════════════

def _init_tamper_csv(csv_path: str):
    if not os.path.isfile(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "camera_id", "start_date", "start_time",
                "end_date", "end_time", "reason", "video_path",
            ])


def _write_tamper_event(csv_path, cam_id, start_dt, end_dt, reason, video_path):
    with open(csv_path, "a", newline="") as f:
        csv.writer(f).writerow([
            f"CAM-{cam_id:03d}",
            start_dt.strftime("%Y-%m-%d"), start_dt.strftime("%H:%M:%S"),
            end_dt.strftime("%Y-%m-%d"),   end_dt.strftime("%H:%M:%S"),
            reason, video_path,
        ])


# ══════════════════════════════════════════════════════════════════
#  TamperingWorker
# ══════════════════════════════════════════════════════════════════

class TamperingWorker:
    """
    Reads frames from SHM and runs ResNet18 AI + optical flow
    tampering detection independently per camera.
    """

    def __init__(
        self,
        model_path:       str,
        shm_name:         str,
        camera_ids:       List[int],
        output_folder:    str         = "Tamper_Logs",
        ignore_regions:   List[Tuple] = None,
        poll_interval_ms: float       = 100.0,
    ):
        self._model_path      = model_path
        self._shm_name        = shm_name
        self._camera_ids      = list(camera_ids)
        self._output_folder   = output_folder
        self._ignore_regions  = ignore_regions or []
        self._poll_interval_s = poll_interval_ms / 1000.0

        self._device    = "cuda" if torch.cuda.is_available() else "cpu"
        self._model     = None
        self._transform = None
        self._labels    = None
        self._reader: Optional[ShmReader] = None
        self._stop_event = threading.Event()

        self._states: Dict[int, _CamTamperState] = {
            cid: _CamTamperState(camera_id=cid) for cid in self._camera_ids
        }

        os.makedirs(output_folder, exist_ok=True)
        self._csv_path = os.path.join(output_folder, "tamper_log.csv")
        _init_tamper_csv(self._csv_path)

    def start(self):
        self._model, self._transform, self._labels = _load_resnet(
            self._model_path, self._device
        )
        self._reader = ShmReader(
            shm_name           = self._shm_name,
            camera_ids         = self._camera_ids,
            batch_size         = 1,
            stale_threshold_ms = 1500.0,
            max_miss_count     = 10,
        )
        if not self._reader.open():
            raise RuntimeError(f"TamperingWorker: failed to open SHM '{self._shm_name}'")
        logger.info("TamperingWorker ready | cameras=%d | device=%s",
                    len(self._camera_ids), self._device)

    def stop(self):
        self._stop_event.set()

    def run(self):
        assert self._reader is not None, "Call start() before run()"
        logger.info("TamperingWorker running")

        last_seq: Dict[int, int] = {cid: 0 for cid in self._camera_ids}

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()

                for cam_id in self._camera_ids:
                    state   = self._states[cam_id]
                    base    = self._reader._slot_base(cam_id)
                    cur_seq = self._reader._read_u64(base, 8)

                    if cur_seq == last_seq[cam_id]:
                        self._check_timeout(state, now)
                        continue

                    frame_rgb = self._reader._read_frame_seqlock(base, cam_id)
                    if frame_rgb is None:
                        continue

                    last_seq[cam_id] = cur_seq

                    # RGB → BGR for OpenCV
                    frame_bgr  = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    gray_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

                    # Detection
                    raw_detection, reason = self._detect(state, frame_bgr, gray_frame, now)

                    # Temporal filter (3s sustained before confirming)
                    confirmed = False
                    if raw_detection:
                        if state.current_tamper_start is None:
                            state.current_tamper_start = now
                        elif (now - state.current_tamper_start) >= TAMPER_CONFIRMATION_DELAY:
                            confirmed = True
                    else:
                        state.current_tamper_start = None

                    if confirmed:
                        state.last_detect_time = now
                        if not state.is_recording:
                            self._start_recording(state, reason)

                    if state.is_recording and frame_bgr is not None:
                        state.video_writer.write(frame_bgr)

                    self._check_timeout(state, now)

                time.sleep(self._poll_interval_s)

        except KeyboardInterrupt:
            logger.info("TamperingWorker interrupted")
        finally:
            self._shutdown()

    def _detect(self, state, frame_bgr, gray_frame, now) -> Tuple[bool, str]:
        # 1. AI first
        ai_label, ai_conf = _ai_predict(
            frame_bgr, self._model, self._transform,
            self._labels, self._device,
        )
        if ai_label == "Tampered":
            logger.info("Camera %d: AI tamper (conf=%.2f)", state.camera_id, ai_conf)
            return True, "AI"

        # 2. Optical flow (only if AI says Normal)
        if state.reference_img is None:
            if (now - state.first_ref_timer) >= WAIT_TIME:
                _set_reference(state, gray_frame, self._ignore_regions)
            return False, ""

        if (now - state.last_ref_update_time) > REF_UPDATE_INTERVAL:
            _set_reference(state, gray_frame, self._ignore_regions)
            return False, ""

        if state.p0_ref is None or len(state.p0_ref) == 0:
            _set_reference(state, gray_frame, self._ignore_regions)
            return False, ""

        moved, total = _optical_flow(state, gray_frame)

        if moved >= state.moved_points_for_tamper:
            if not state.optical_flow_tamper_active:
                state.optical_flow_tamper_active = True
                state.optical_flow_tamper_start  = now
            elif (now - state.optical_flow_tamper_start) > WAIT_TIME:
                logger.info("Camera %d: persistent motion → adapting reference", state.camera_id)
                _set_reference(state, gray_frame, self._ignore_regions)
                state.optical_flow_tamper_active = False
                return False, ""
            logger.debug("Camera %d: optical flow tamper | moved=%d/%d",
                         state.camera_id, moved, total)
            return True, "OpticalFlow"

        state.optical_flow_tamper_active = False
        return False, ""

    def _start_recording(self, state: _CamTamperState, reason: str):
        ts       = time.strftime("%Y%m%d_%H%M%S")
        filename = f"cam{state.camera_id:03d}_tamper_{ts}.mp4"
        path     = os.path.join(self._output_folder, filename)
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        state.video_writer   = cv2.VideoWriter(path, fourcc, RECORDER_FPS, (PROC_WIDTH, PROC_HEIGHT))
        state.output_path    = path
        state.event_start_dt = datetime.now()
        state.is_recording   = True
        state.total_tamper_events += 1
        logger.info("Camera %d: 🎥 TAMPER RECORDING | reason=%s | %s",
                    state.camera_id, reason, filename)

    def _stop_recording(self, state: _CamTamperState):
        if not state.is_recording:
            return
        end_dt = datetime.now()
        if state.video_writer:
            state.video_writer.release()
            state.video_writer = None
        _write_tamper_event(self._csv_path, state.camera_id,
                            state.event_start_dt, end_dt, "Tampered", state.output_path)
        logger.info("Camera %d: 💾 Tamper clip saved → %s",
                    state.camera_id, os.path.basename(state.output_path))
        state.is_recording = False

    def _check_timeout(self, state: _CamTamperState, now: float):
        if state.is_recording and (now - state.last_detect_time) > NOTIF_TIMEOUT:
            self._stop_recording(state)

    def _shutdown(self):
        for state in self._states.values():
            if state.is_recording:
                self._stop_recording(state)
        if self._reader:
            self._reader.close()
        logger.info("TamperingWorker shutdown complete")
        for cam_id, state in sorted(self._states.items()):
            logger.info("  Camera %3d | tamper_events=%d", cam_id, state.total_tamper_events)