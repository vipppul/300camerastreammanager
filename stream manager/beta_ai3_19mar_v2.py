#!/usr/bin/env python3
"""
Unified AI Video Processor — Multiprocess + Shared Memory Edition
=================================================================

Architecture:
  Main Process
    ├── Kafka Consumer  →  DecodeQueue
    ├── Decode Pool     (N child processes, NVDEC / cv2)
    │     └── decode once → SharedMemory → fan-out to model queues
    ├── ModelProcessManager  (scaling thread)
    │     ├── FireSmoke pool   [1 … MAX processes, auto-scale]
    │     └── Tampering pool   [1 … MAX processes, auto-scale]
    └── SHMCleanupManager  (ref-count thread, frees SHM blocks)

Shared Memory Lifecycle:
  1. DecodeWorker allocs SharedMemory, writes (N,H,W,C) frame array
  2. Registers block with SHMCleanupManager  →  ref_count = n_models
  3. Fans SHMFrameHandle  (name + shape + dtype)  to each model queue
  4. Closes its own handle  (cleanup manager keeps it alive)
  5. Each ModelProcess: attach → infer → close → signal "done"
  6. SHMCleanupManager decrements ref; unlinks block when count = 0

Design notes:
  - frame_skip is shared across all models (single decode pass).
    tamper_frame_skip is kept in config for forward compatibility but
    is not used in this architecture — both models receive the same
    sampled frames.
  - Tampering model applies its own cv2.resize() inside infer(),
    so decode always emits full-resolution frames.
  - Kafka publishing from model processes is intentionally deferred
    (stub ALERT log). See TODO marker in BaseModelProcess.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from dotenv import load_dotenv
from kafka import KafkaConsumer
from torchvision import models
from ultralytics import YOLO

try:
    from torchcodec.decoders import VideoDecoder as TorchCodecDecoder
    _TORCHCODEC_IMPORTABLE = True
except ImportError:
    _TORCHCODEC_IMPORTABLE = False

load_dotenv()


# ─── Logging ─────────────────────────────────────────────────────────────────
_LOG_FMT  = "%(asctime)s │ %(levelname)-7s │ %(name)-28s │ %(message)s"
_LOG_DATE = "%Y-%m-%d %H:%M:%S"


def _init_logging(level: int = logging.INFO) -> None:
    """Call once per process (main + every child)."""
    logging.basicConfig(level=level, format=_LOG_FMT, datefmt=_LOG_DATE)


_init_logging()
logger = logging.getLogger("ai_processor")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

class ModelType(Enum):
    FIRE_SMOKE       = auto()
    CAMERA_TAMPERING = auto()
    ANPR             = auto()

    @classmethod
    def from_string(cls, raw: str) -> "ModelType":
        key = raw.upper().strip().replace(" ", "_")
        aliases: dict[str, "ModelType"] = {
            "FIRE_SMOKE_DETECTION": cls.FIRE_SMOKE,
            "FIRE_SMOKE":           cls.FIRE_SMOKE,
            "FIRE_DETECTION":       cls.FIRE_SMOKE,
            "CAMERA_TAMPERING":     cls.CAMERA_TAMPERING,
            "ANPR":                 cls.ANPR,
        }
        result = aliases.get(key)
        if result is None:
            raise ValueError(f"Unknown model type: {raw!r}")
        return result


@dataclass(frozen=True)
class InferenceConfig:

    # ── Hardware ──────────────────────────────────────────────────
    force_cpu: bool = bool(os.getenv("FORCE_CPU", ""))

    # ── Decode pool ───────────────────────────────────────────────
    decode_workers: int = int(os.getenv("DECODE_WORKERS", "2"))

    # ── Model process scaling ─────────────────────────────────────
    model_process_min:    int   = int(os.getenv("MODEL_PROCESS_MIN",    "1"))
    model_process_max:    int   = int(os.getenv("MODEL_PROCESS_MAX",    "4"))
    scale_up_threshold:   int   = int(os.getenv("SCALE_UP_THRESHOLD",  "20"))
    scale_check_interval: float = float(os.getenv("SCALE_CHECK_INTERVAL", "5.0"))

    # ── Batching & precision ──────────────────────────────────────
    batch_size:     int  = int(os.getenv("BATCH_SIZE", "16"))
    half_precision: bool = os.getenv("HALF_PRECISION", "true").lower() in (
        "true", "1", "yes"
    )

    # ── Frame sampling ────────────────────────────────────────────
    # Single frame_skip used by decode pool (one decode pass per segment).
    frame_skip:        int = int(os.getenv("FRAME_SKIP",        "15"))
    tamper_frame_skip: int = int(os.getenv("TAMPER_FRAME_SKIP", "20"))  # legacy

    # ── YOLO ──────────────────────────────────────────────────────
    yolo_imgsz:           int   = int(os.getenv("YOLO_IMGSZ",         "640"))
    yolo_model_path:      str   = os.getenv("YOLO_MODEL_PATH",        "model/best_5Oct.pt")
    confidence_fire:      float = float(os.getenv("CONFIDENCE_FIRE",  "0.70"))
    confidence_smoke:     float = float(os.getenv("CONFIDENCE_SMOKE", "0.80"))
    saturation_threshold: int   = int(os.getenv("SATURATION_THRESHOLD", "105"))

    # ── Tampering (ResNet-18) ─────────────────────────────────────
    # Resize is applied inside TamperingProcess.infer(), not at decode.
    tamper_model_path: str            = os.getenv("TAMPER_MODEL_PATH", "resnet_tamper_model_v1.pth")
    tamper_resize:     tuple[int,int] = (1280, 720)
    tamper_batch_size: int            = int(os.getenv("TAMPER_BATCH_SIZE", "6"))

    # ── Kafka ─────────────────────────────────────────────────────
    kafka_brokers:        str = os.getenv("KAFKA_BROKERS",         "127.0.0.1:9092")
    kafka_consumer_topic: str = os.getenv("KAFKA_CONSUMER_TOPIC",  "video-segments")
    kafka_producer_topic: str = os.getenv("KAFKA_PRODUCER_TOPIC",  "vms.events.critical")
    kafka_group_id:       str = os.getenv("KAFKA_GROUP_ID",        "ai-processor")

    # ── Queue depths ──────────────────────────────────────────────
    decode_queue_depth: int = int(os.getenv("DECODE_QUEUE_DEPTH", "64"))
    model_queue_depth:  int = int(os.getenv("MODEL_QUEUE_DEPTH",  "256"))

    # ── Segment cleanup ───────────────────────────────────────────
    # Delete video segment files from disk after all models finish.
    # Prevents disk from filling up when running many cameras.
    delete_after_processing: bool = os.getenv(
        "DELETE_AFTER_PROCESSING", "true"
    ).lower() in ("true", "1", "yes")

    # ── Timeouts ──────────────────────────────────────────────────
    queue_get_timeout:   float = 0.2
    consumer_timeout_ms: int   = 200

    @property
    def device(self) -> torch.device:
        if self.force_cpu:
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def use_half(self) -> bool:
        return self.half_precision and self.device.type == "cuda"

    def validate(self) -> None:
        if self.frame_skip < 1:
            raise ValueError("FRAME_SKIP must be ≥ 1")
        if self.batch_size < 1:
            raise ValueError("BATCH_SIZE must be ≥ 1")
        if not 0.0 < self.confidence_fire <= 1.0:
            raise ValueError("CONFIDENCE_FIRE must be in (0, 1]")
        if not 0.0 < self.confidence_smoke <= 1.0:
            raise ValueError("CONFIDENCE_SMOKE must be in (0, 1]")
        logger.info(
            "Config OK │ device=%s half=%s batch=%d "
            "decode_workers=%d model_procs=%d–%d",
            self.device, self.use_half, self.batch_size,
            self.decode_workers, self.model_process_min, self.model_process_max,
        )


CFG = InferenceConfig()


# ═══════════════════════════════════════════════════════════════════════════════
# 2. DOMAIN MODELS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SegmentJob:
    """Main process → Decode workers via decode_q."""
    camera_id:   str
    file_path:   str
    timestamp:   Optional[str]
    model_types: list[ModelType]


@dataclass
class SHMFrameHandle:
    """
    Decode worker → Model process  (via per-model mp.Queue).

    Points to a SharedMemory block holding all sampled frames from
    one video segment as a contiguous (N, H, W, C) uint8 array.
    Model process attaches by name — zero copy, no serialisation.
    """
    shm_name:     str            # SharedMemory.name
    shape:        tuple          # (N_frames, H, W, C)
    dtype:        str            # numpy dtype string  e.g. "|u1"
    camera_id:    str
    segment_path: str
    timestamp:    Optional[str]
    model_type:   ModelType


@dataclass
class SHMRegistration:
    """Decode worker → SHMCleanupManager."""
    shm_name:     str
    total_refs:   int   # how many model processes will read this block
    segment_path: str   # file to delete after all models finish (if enabled)


@dataclass
class DetectionEvent:
    camera_id:   str
    event_type:  str
    description: str
    confidence:  float

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id":   str(uuid.uuid4()),
            "camera_id":  self.camera_id,
            "event_type": self.event_type,
            "timestamp":  datetime.now(timezone.utc).isoformat(),
            "confidence": round(self.confidence, 4),
            "description": self.description,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. NVDEC / CPU FRAME READER
# ═══════════════════════════════════════════════════════════════════════════════

# Probed once per process in the decode worker entry point.
_NVDEC_AVAILABLE: bool = False


def _probe_nvdec() -> bool:
    if not _TORCHCODEC_IMPORTABLE:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        from torchcodec.decoders import VideoDecoder as _VD  # noqa: F401
        return True
    except Exception:
        return False


class FrameReader:
    """
    Decode a video segment to a list of BGR numpy frames.

    NVDEC path  (TorchCodec):
      get_frames_in_range(0, total, step=frame_skip)
      → one sequential NVDEC pass, no random seeks
      → frames arrive as [N,C,H,W] CUDA uint8, permuted to [H,W,C] CPU

    CPU fallback (cv2):
      grab() every frame, retrieve() only sampled ones.

    Always returns full-resolution frames.
    Each model process applies its own resize/crop during preprocessing.
    """

    @staticmethod
    def read(
        path: Path,
        frame_skip: int,
        device: torch.device,
    ) -> tuple[list[np.ndarray], int, str]:
        """Returns (frames, total_frame_count, backend_str)."""
        if _NVDEC_AVAILABLE:
            try:
                return FrameReader._gpu(path, frame_skip, device)
            except Exception as e:
                logger.debug("NVDEC error (%s) → cv2 fallback", e)
        return FrameReader._cpu(path, frame_skip)

    @staticmethod
    def _gpu(
        path: Path, frame_skip: int, device: torch.device
    ) -> tuple[list[np.ndarray], int, str]:
        decoder = TorchCodecDecoder(str(path), device=str(device))
        total = len(decoder)
        if total == 0:
            return [], 0, "nvdec"
        batch   = decoder.get_frames_in_range(start=0, stop=total, step=frame_skip)
        tensors = batch.data                        # [N, C, H, W] CUDA uint8
        frames  = []
        for i in range(tensors.shape[0]):
            f = tensors[i].permute(1, 2, 0).cpu().numpy()
            frames.append(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        return frames, total, "nvdec"

    @staticmethod
    def _cpu(
        path: Path, frame_skip: int
    ) -> tuple[list[np.ndarray], int, str]:
        frames, n = [], 0
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            while cap.grab():
                n += 1
                if n % frame_skip != 0:
                    continue
                ok, frame = cap.retrieve()
                if ok:
                    frames.append(frame)
            cap.release()
        return frames, n, "cpu"


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SHARED MEMORY UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def frames_to_shm(
    frames: list[np.ndarray],
) -> tuple[SharedMemory, tuple, str]:
    """
    Stack frames into a contiguous (N,H,W,C) array and write to a new
    SharedMemory block.

    Returns (shm, shape, dtype_str).
    Caller must call shm.close() after handing the name off to the
    cleanup manager — the manager holds a separate attachment to keep
    the block alive until all consumers are done.
    """
    arr = np.stack(frames, axis=0)              # (N, H, W, C)
    shm = SharedMemory(create=True, size=arr.nbytes)
    buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
    buf[:] = arr
    return shm, arr.shape, arr.dtype.str        # e.g. "|u1"


def attach_shm(
    name: str, shape: tuple, dtype_str: str
) -> tuple[SharedMemory, np.ndarray]:
    """
    Attach to an existing block and return a numpy view over it.
    Caller must call shm.close() when done, then put the name on
    the shm_done_q so the cleanup manager can decrement the ref count.
    """
    shm = SharedMemory(name=name, create=False)
    arr = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shm.buf)
    return shm, arr


# ═══════════════════════════════════════════════════════════════════════════════
# 5. SHM CLEANUP MANAGER  (daemon thread, runs in main process)
# ═══════════════════════════════════════════════════════════════════════════════

class SHMCleanupManager(threading.Thread):
    """
    Reference-count tracker for SharedMemory blocks.

    Input queues:
      register_q  ←  SHMRegistration(shm_name, total_refs)
                      sent by each decode worker after fan-out
      done_q      ←  str (shm_name)
                      sent by each model process when it closes its view

    When a block's ref count reaches 0:
      shm.close() + shm.unlink()  →  OS reclaims the memory

    The manager opens its own attachment on registration so the block
    stays mapped even after the decode worker closes its handle.
    """

    _POLL_S = 0.01

    def __init__(
        self,
        register_q: mp.Queue,
        done_q:     mp.Queue,
        shutdown:   threading.Event,
    ) -> None:
        super().__init__(name="SHMCleanup", daemon=True)
        self._reg_q   = register_q
        self._done_q  = done_q
        self._shutdown = shutdown
        # shm_name → (SharedMemory handle, remaining_ref_count, segment_path)
        self._blocks: dict[str, tuple[SharedMemory, int, str]] = {}
        self._log = logging.getLogger("shm.cleanup")

    def run(self) -> None:
        while not self._shutdown.is_set():
            self._tick()
            time.sleep(self._POLL_S)
        # Final drain
        for _ in range(50):
            self._tick()
        # Force-free anything left
        for name, (shm, _, _path) in list(self._blocks.items()):
            self._free(name, shm, _path)

    # ── Internal ──────────────────────────────────────────────────

    def _tick(self) -> None:
        self._drain(self._reg_q,  self._on_register)
        self._drain(self._done_q, self._on_done)

    @staticmethod
    def _drain(q: mp.Queue, handler) -> None:
        while True:
            try:
                handler(q.get_nowait())
            except Exception:
                break

    def _on_register(self, reg: SHMRegistration) -> None:
        try:
            shm = SharedMemory(name=reg.shm_name, create=False)
            self._blocks[reg.shm_name] = (shm, reg.total_refs, reg.segment_path)
            self._log.debug(
                "Registered shm=%s refs=%d path=%s",
                reg.shm_name, reg.total_refs, reg.segment_path,
            )
        except Exception as exc:
            self._log.error(
                "Cannot attach to shm=%s: %s", reg.shm_name, exc
            )

    def _on_done(self, shm_name: str) -> None:
        entry = self._blocks.get(shm_name)
        if entry is None:
            return
        shm, refs, segment_path = entry
        refs -= 1
        if refs <= 0:
            self._free(shm_name, shm, segment_path)
            del self._blocks[shm_name]
        else:
            self._blocks[shm_name] = (shm, refs, segment_path)

    def _free(self, name: str, shm: SharedMemory, segment_path: str = "") -> None:
        try:
            shm.close()
            shm.unlink()
            self._log.debug("Freed shm=%s", name)
        except Exception as exc:
            self._log.warning("SHM free error %s: %s", name, exc)

        # Delete the video segment file once all models are done with it
        if segment_path and CFG.delete_after_processing:
            try:
                p = Path(segment_path)
                if p.exists():
                    p.unlink()
                    self._log.debug("Deleted segment %s", segment_path)
            except Exception as exc:
                self._log.warning(
                    "Segment delete failed %s: %s", segment_path, exc
                )


# ═══════════════════════════════════════════════════════════════════════════════
# 6. DECODE WORKER  (one function, runs in N child processes)
# ═══════════════════════════════════════════════════════════════════════════════

def _decode_worker_fn(
    worker_id:    int,
    decode_q:     mp.Queue,
    model_queues: dict[ModelType, mp.Queue],
    shm_reg_q:    mp.Queue,
    config:       InferenceConfig,
    shutdown:     mp.Event,
) -> None:
    """
    Loop:
      1. Pull SegmentJob from decode_q
      2. Decode video ONCE  (NVDEC → cv2 fallback)  →  sampled BGR frames
      3. Write frames to a new SharedMemory block
      4. Register block with SHMCleanupManager  (ref_count = len(model_types))
      5. Fan-out one SHMFrameHandle per model type to the correct queue
      6. Close our own shm handle  (cleanup manager keeps block alive)
    """
    log = logging.getLogger(f"decode.{worker_id}")
    log.info("Decode worker %d online", worker_id)

    global _NVDEC_AVAILABLE
    _NVDEC_AVAILABLE = _probe_nvdec()
    device = config.device

    log.info(
        "Decode backend: %s (device=%s)",
        "NVDEC" if _NVDEC_AVAILABLE else "cv2-CPU", device,
    )

    while not shutdown.is_set():
        try:
            job: SegmentJob = decode_q.get(timeout=config.queue_get_timeout)
        except Exception:
            continue

        path = Path(job.file_path)
        if not path.exists():
            log.warning("Segment missing: %s", path)
            continue

        # ── 1. Decode ────────────────────────────────────────────────
        t_dec = time.perf_counter()
        try:
            frames, total, backend = FrameReader.read(
                path, config.frame_skip, device
            )
        except Exception:
            log.exception("Decode error: %s", path)
            continue

        decode_ms = (time.perf_counter() - t_dec) * 1000

        if not frames:
            log.warning("0 frames decoded from %s", path.name)
            continue

        # ── 2. Write to SharedMemory ─────────────────────────────────
        try:
            shm, shape, dtype_str = frames_to_shm(frames)
        except Exception:
            log.exception("SHM alloc failed for %s", path.name)
            continue

        n_models = len(job.model_types)
        mb = (np.prod(shape) * np.dtype(dtype_str).itemsize) / 1e6

        # ── 3. Register BEFORE fanning out ───────────────────────────
        shm_reg_q.put(SHMRegistration(
            shm_name     = shm.name,
            total_refs   = n_models,
            segment_path = str(path),
        ))

        # ── 4. Fan-out ───────────────────────────────────────────────
        for model_type in job.model_types:
            q = model_queues.get(model_type)
            if q is None:
                log.warning("No queue registered for %s", model_type.name)
                continue
            handle = SHMFrameHandle(
                shm_name     = shm.name,
                shape        = shape,
                dtype        = dtype_str,
                camera_id    = job.camera_id,
                segment_path = str(path),
                timestamp    = job.timestamp,
                model_type   = model_type,
            )
            try:
                q.put(handle, timeout=2.0)
            except Exception:
                log.warning(
                    "Model queue full (%s) — dropping cam=%s",
                    model_type.name, job.camera_id,
                )

        # ── 5. Release our handle ────────────────────────────────────
        shm.close()

        log.info(
            "cam=%-12s frames=%d/%d [%s] decode=%.0fms "
            "shm=%s (%.1f MB) → %s",
            job.camera_id, len(frames), total, backend, decode_ms,
            shm.name, mb, [m.name for m in job.model_types],
        )

    log.info("Decode worker %d exiting", worker_id)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. BASE MODEL PROCESS
# ═══════════════════════════════════════════════════════════════════════════════

class BaseModelProcess(ABC):
    """
    Abstract base for all model worker processes.

    Each runs in a dedicated child process.
    Multiple instances of the same subclass may be alive simultaneously
    (auto-scaling handled by ModelProcessManager).

    Per-job flow:
      1. Pull SHMFrameHandle from model_q
      2. Attach to SharedMemory  →  zero-copy numpy view
      3. Call self.infer()  →  Optional[DetectionEvent]
      4. shm.close()
      5. shm_done_q.put(shm_name)  →  cleanup manager decrements ref
    """

    def __init__(
        self,
        process_id: int,
        model_q:    mp.Queue,
        shm_done_q: mp.Queue,
        config:     InferenceConfig,
        shutdown:   mp.Event,
    ) -> None:
        self.pid        = process_id
        self.model_q    = model_q
        self.shm_done_q = shm_done_q
        self.config     = config
        self.device     = config.device
        self.shutdown   = shutdown
        self.log        = logging.getLogger(
            f"{self.__class__.__name__}.{process_id}"
        )

    @abstractmethod
    def load(self) -> None:
        """Load and warm up the model. Called once on process start."""
        ...

    @abstractmethod
    def infer(
        self, frames: np.ndarray, handle: SHMFrameHandle
    ) -> Optional[DetectionEvent]:
        """
        Run inference on frames array  (N, H, W, C) BGR uint8.
        Return a DetectionEvent on detection, else None.
        """
        ...

    def run(self) -> None:
        self.log.info("Starting — loading model …")
        try:
            self.load()
        except Exception:
            self.log.exception("Model load failed — process exiting")
            return
        self.log.info("Model ready — waiting for jobs")

        while not self.shutdown.is_set():
            try:
                handle: SHMFrameHandle = self.model_q.get(
                    timeout=self.config.queue_get_timeout
                )
            except Exception:
                continue

            # Attach to shared memory
            try:
                shm, frames = attach_shm(
                    handle.shm_name, handle.shape, handle.dtype
                )
            except Exception:
                self.log.exception(
                    "SHM attach failed (shm=%s)", handle.shm_name
                )
                self.shm_done_q.put(handle.shm_name)
                continue

            t0    = time.perf_counter()
            event: Optional[DetectionEvent] = None
            try:
                event = self.infer(frames, handle)
            except Exception:
                self.log.exception(
                    "Inference error cam=%s", handle.camera_id
                )
            finally:
                shm.close()
                self.shm_done_q.put(handle.shm_name)  # always signal done

            infer_ms = (time.perf_counter() - t0) * 1000
            self.log.info(
                "cam=%-12s infer=%.0fms alert=%s",
                handle.camera_id, infer_ms, event is not None,
            )

            if event:
                # TODO: publish DetectionEvent to Kafka
                #   Publisher design deferred — will be added once the
                #   inter-process publish strategy is confirmed.
                self.log.warning(
                    "ALERT │ cam=%-12s │ %-20s │ conf=%.2f │ %s",
                    event.camera_id, event.event_type,
                    event.confidence, event.description,
                )

        self.log.info("Process %d exiting", self.pid)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. FIRE / SMOKE MODEL PROCESS
# ═══════════════════════════════════════════════════════════════════════════════

class FireSmokeProcess(BaseModelProcess):
    """
    YOLOv8 fire and smoke detection.

    Each process loads its own YOLO instance (no shared GPU memory
    between processes — intentional for process isolation and scaling).
    Batched inference over frame_skip-sampled frames from one segment.
    Plausibility check (HSV saturation + hue) filters false positives.
    """

    _CLASS_FIRE  = 0
    _CLASS_SMOKE = 1

    def load(self) -> None:
        path = self.config.yolo_model_path
        if not Path(path).exists():
            raise FileNotFoundError(f"YOLO weights not found: {path}")

        self._model = YOLO(path)
        self.log.info("Warming up YOLO (batch sizes 1 and %d) …", self.config.batch_size)
        dummy = np.zeros(
            (self.config.yolo_imgsz, self.config.yolo_imgsz, 3), dtype=np.uint8
        )
        for bs in [1, self.config.batch_size]:
            for _ in range(3):
                self._model.predict(
                    source   = [dummy] * bs,
                    imgsz    = self.config.yolo_imgsz,
                    conf     = 0.5,
                    verbose  = False,
                    device   = self.device.type,
                    half     = self.config.use_half,
                )
        self.log.info("✅ YOLO ready  (pid=%d)", os.getpid())

    def infer(
        self, frames: np.ndarray, handle: SHMFrameHandle
    ) -> Optional[DetectionEvent]:
        N        = frames.shape[0]
        bs       = self.config.batch_size
        min_conf = min(self.config.confidence_fire, self.config.confidence_smoke)

        for start in range(0, N, bs):
            batch   = [frames[i] for i in range(start, min(start + bs, N))]
            results = self._model.predict(
                source  = batch,
                conf    = min_conf,
                imgsz   = self.config.yolo_imgsz,
                verbose = False,
                device  = self.device.type,
                half    = self.config.use_half,
            )
            for frame, result in zip(batch, results):
                event = self._check(frame, result, handle.camera_id)
                if event:
                    return event
        return None

    def _check(
        self,
        frame:     np.ndarray,
        result,
        camera_id: str,
    ) -> Optional[DetectionEvent]:
        for box in result.boxes:
            conf   = float(box.conf[0])
            cls_id = int(box.cls[0])

            if cls_id == self._CLASS_FIRE and conf > self.config.confidence_fire:
                if self._plausible_fire(frame, box.xyxy[0]):
                    return DetectionEvent(
                        camera_id, "fire_detected", "Fire detected", conf
                    )

            if cls_id == self._CLASS_SMOKE and conf > self.config.confidence_smoke:
                return DetectionEvent(
                    camera_id, "smoke_detected", "Smoke detected", conf
                )
        return None

    def _plausible_fire(
        self, frame: np.ndarray, bbox: torch.Tensor
    ) -> bool:
        h, w = frame.shape[:2]
        x1 = max(0, int(bbox[0]));  y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[2])); y2 = min(h, int(bbox[3]))
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        if float(np.mean(hsv[:, :, 1])) < self.config.saturation_threshold:
            return False
        hue = float(np.median(hsv[:, :, 0]))
        return (0 <= hue <= 25) or (165 <= hue <= 180)


# ═══════════════════════════════════════════════════════════════════════════════
# 9. TAMPERING MODEL PROCESS
# ═══════════════════════════════════════════════════════════════════════════════

class TamperingProcess(BaseModelProcess):
    """
    ResNet-18 camera-tampering classifier.

    Receives full-resolution frames from shared memory.
    Applies cv2.resize() to tamper_resize inside infer()
    (keeping decode fully resolution-agnostic).
    """

    _TAMPERED = 1

    _TRANSFORM = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def load(self) -> None:
        model     = models.resnet18(weights=None)
        model.fc  = nn.Linear(model.fc.in_features, 2)
        path      = self.config.tamper_model_path

        if Path(path).exists():
            state = torch.load(path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            self.log.info("Tamper weights loaded from %s", path)
        else:
            self.log.warning(
                "Tamper weights missing (%s) — using random init", path
            )

        self._model = model.to(self.device).eval()

        self.log.info("Warming up ResNet …")
        dummy = torch.randn(
            self.config.tamper_batch_size, 3, 224, 224, device=self.device
        )
        with torch.no_grad():
            for _ in range(5):
                self._model(dummy)
        self.log.info("✅ Tamper model ready  (pid=%d)", os.getpid())

    def infer(
        self, frames: np.ndarray, handle: SHMFrameHandle
    ) -> Optional[DetectionEvent]:
        N  = frames.shape[0]
        bs = self.config.tamper_batch_size
        tw, th = self.config.tamper_resize

        with torch.no_grad():
            for start in range(0, N, bs):
                batch: list[torch.Tensor] = []
                for i in range(start, min(start + bs, N)):
                    resized = cv2.resize(frames[i], (tw, th))
                    batch.append(self._TRANSFORM(resized))

                tensors = torch.stack(batch).to(self.device)
                preds   = self._model(tensors).argmax(dim=1)

                if (preds == self._TAMPERED).any():
                    return DetectionEvent(
                        handle.camera_id,
                        "camera_tampering",
                        "Camera blocked",
                        0.95,
                    )
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# 10. ANPR MODEL PROCESS  (stub)
# ═══════════════════════════════════════════════════════════════════════════════

class ANPRProcess(BaseModelProcess):

    def load(self) -> None:
        self.log.info("ANPR process initialised (stub)  pid=%d", os.getpid())

    def infer(
        self, frames: np.ndarray, handle: SHMFrameHandle
    ) -> Optional[DetectionEvent]:
        return None


# ── Model → Process class registry ─────────────────────────────────────────

_PROCESS_CLS: dict[ModelType, type[BaseModelProcess]] = {
    ModelType.FIRE_SMOKE:       FireSmokeProcess,
    ModelType.CAMERA_TAMPERING: TamperingProcess,
    ModelType.ANPR:             ANPRProcess,
}


# ═══════════════════════════════════════════════════════════════════════════════
# 11. PROCESS ENTRY POINTS  (module-level → picklable with 'spawn')
# ═══════════════════════════════════════════════════════════════════════════════

def _decode_entry(
    worker_id:    int,
    decode_q:     mp.Queue,
    model_queues: dict[ModelType, mp.Queue],
    shm_reg_q:    mp.Queue,
    config:       InferenceConfig,
    shutdown:     mp.Event,
) -> None:
    _init_logging()
    _decode_worker_fn(
        worker_id, decode_q, model_queues, shm_reg_q, config, shutdown
    )


def _model_entry(
    process_cls: type[BaseModelProcess],
    process_id:  int,
    model_q:     mp.Queue,
    shm_done_q:  mp.Queue,
    config:      InferenceConfig,
    shutdown:    mp.Event,
) -> None:
    _init_logging()
    proc = process_cls(process_id, model_q, shm_done_q, config, shutdown)
    proc.run()


# ═══════════════════════════════════════════════════════════════════════════════
# 12. MODEL PROCESS MANAGER  (daemon thread, runs in main process)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class _ProcEntry:
    process:    mp.Process
    model_type: ModelType
    process_id: int


class ModelProcessManager(threading.Thread):
    """
    Manages a pool of model worker processes per ModelType.

    Responsibilities:
      - Spawn model_process_min processes per type at startup
      - Periodically poll queue depths → scale up if overloaded
      - Detect dead processes → restart them automatically
      - Respect model_process_max ceiling per model type
    """

    def __init__(
        self,
        model_queues:  dict[ModelType, mp.Queue],
        shm_done_q:    mp.Queue,
        config:        InferenceConfig,
        shutdown:      threading.Event,
        mp_shutdown:   mp.Event,
    ) -> None:
        super().__init__(name="ModelProcManager", daemon=True)
        self._queues     = model_queues
        self._done_q     = shm_done_q
        self._cfg        = config
        self._shutdown   = shutdown
        self._mp_shutdown = mp_shutdown
        self._procs:   list[_ProcEntry]          = []
        self._counter: dict[ModelType, int]       = {m: 0 for m in ModelType}
        self._lock = threading.Lock()
        self._log  = logging.getLogger("model.proc.manager")

    # ── Public ───────────────────────────────────────────────────

    def start_initial(self) -> None:
        """Spawn minimum processes before the Kafka consumer starts."""
        for model_type in _PROCESS_CLS:
            for _ in range(self._cfg.model_process_min):
                self._spawn(model_type)

    # ── Thread loop ───────────────────────────────────────────────

    def run(self) -> None:
        while not self._shutdown.is_set():
            self._check_and_scale()
            self._restart_dead()
            time.sleep(self._cfg.scale_check_interval)
        self._terminate_all()

    # ── Scaling ───────────────────────────────────────────────────

    def _check_and_scale(self) -> None:
        for model_type, q in self._queues.items():
            depth = q.qsize()
            if depth >= self._cfg.scale_up_threshold:
                self._log.info(
                    "Queue depth=%d for %s → scale-up attempt",
                    depth, model_type.name,
                )
                self._spawn(model_type)

    def _spawn(self, model_type: ModelType) -> None:
        """Spawn one new process for model_type if under max."""
        with self._lock:
            alive = sum(
                1 for e in self._procs
                if e.model_type == model_type and e.process.is_alive()
            )
            if alive >= self._cfg.model_process_max:
                self._log.debug(
                    "%s already at max (%d)", model_type.name, alive
                )
                return
            self._counter[model_type] += 1
            pid = self._counter[model_type]

        # Build and start process outside the lock
        p = mp.Process(
            target = _model_entry,
            args   = (
                _PROCESS_CLS[model_type],
                pid,
                self._queues[model_type],
                self._done_q,
                self._cfg,
                self._mp_shutdown,
            ),
            name   = f"{model_type.name}-{pid}",
            daemon = True,
        )
        p.start()

        with self._lock:
            self._procs.append(_ProcEntry(p, model_type, pid))

        self._log.info(
            "Spawned %s process #%d  pid=%d", model_type.name, pid, p.pid
        )

    # ── Health ────────────────────────────────────────────────────

    def _restart_dead(self) -> None:
        dead: list[_ProcEntry] = []
        with self._lock:
            for entry in self._procs:
                if not entry.process.is_alive():
                    dead.append(entry)
            for entry in dead:
                self._procs.remove(entry)

        for entry in dead:
            self._log.warning(
                "%s process #%d died (exitcode=%s) — restarting",
                entry.model_type.name, entry.process_id,
                entry.process.exitcode,
            )
            self._spawn(entry.model_type)

    # ── Shutdown ─────────────────────────────────────────────────

    def _terminate_all(self) -> None:
        with self._lock:
            procs = list(self._procs)
        for entry in procs:
            entry.process.join(timeout=5)
            if entry.process.is_alive():
                entry.process.terminate()
                self._log.debug("Terminated %s", entry.process.name)
        self._log.info("All model processes terminated")


# ═══════════════════════════════════════════════════════════════════════════════
# 13. APPLICATION  (main process orchestrator)
# ═══════════════════════════════════════════════════════════════════════════════

class Application:
    """
    Owns and wires together:
      - Kafka consumer (this thread)
      - Decode process pool
      - Model process pools (via ModelProcessManager)
      - SHM cleanup manager
      - All inter-process queues
    """

    def __init__(self, config: InferenceConfig) -> None:
        self._cfg = config

        # Shutdown signals
        self._thread_shutdown = threading.Event()   # for threads in main proc
        self._mp_shutdown     = mp.Event()           # for child processes

        # ── Queues ────────────────────────────────────────────────
        self._decode_q: mp.Queue = mp.Queue(maxsize=config.decode_queue_depth)

        self._model_queues: dict[ModelType, mp.Queue] = {
            mt: mp.Queue(maxsize=config.model_queue_depth)
            for mt in _PROCESS_CLS
        }

        # SHM lifecycle queues
        self._shm_reg_q:  mp.Queue = mp.Queue()   # decode → cleanup manager
        self._shm_done_q: mp.Queue = mp.Queue()   # model procs → cleanup manager

        # ── Components ────────────────────────────────────────────
        self._cleanup_mgr = SHMCleanupManager(
            self._shm_reg_q, self._shm_done_q, self._thread_shutdown
        )
        self._model_mgr = ModelProcessManager(
            self._model_queues, self._shm_done_q,
            config, self._thread_shutdown, self._mp_shutdown,
        )
        self._decode_procs: list[mp.Process] = []
        self._consumer: Optional[KafkaConsumer] = None

    # ── Lifecycle ─────────────────────────────────────────────────

    def start(self) -> None:
        self._cfg.validate()
        cv2.ocl.setUseOpenCL(False)
        self._install_signal_handlers()

        self._cleanup_mgr.start()
        self._start_decode_pool()
        self._model_mgr.start_initial()
        self._model_mgr.start()

        self._consumer = self._connect_kafka()

        logger.info("═" * 70)
        logger.info(
            "AI Processor online │ decode_workers=%d │ "
            "model_procs_per_type=%d–%d │ topic=%s",
            self._cfg.decode_workers,
            self._cfg.model_process_min,
            self._cfg.model_process_max,
            self._cfg.kafka_consumer_topic,
        )
        logger.info("═" * 70)

        self._consume_loop()

    def shutdown(self) -> None:
        logger.info("Shutdown requested …")
        self._mp_shutdown.set()
        self._thread_shutdown.set()

        if self._consumer:
            self._consumer.close()

        for p in self._decode_procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()

        logger.info("Shutdown complete")

    # ── Kafka ─────────────────────────────────────────────────────

    def _connect_kafka(self) -> KafkaConsumer:
        for attempt in range(1, 6):
            try:
                consumer = KafkaConsumer(
                    self._cfg.kafka_consumer_topic,
                    bootstrap_servers    = self._cfg.kafka_brokers,
                    value_deserializer   = lambda m: json.loads(m.decode("utf-8")),
                    auto_offset_reset    = "latest",
                    group_id             = self._cfg.kafka_group_id,
                    consumer_timeout_ms  = self._cfg.consumer_timeout_ms,
                    fetch_max_wait_ms    = 100,
                    max_poll_records     = 10,
                )
                logger.info("Kafka consumer connected (attempt %d)", attempt)
                return consumer
            except Exception:
                logger.warning("Kafka connect attempt %d/5 failed", attempt)
                time.sleep(2.0 * attempt)

        logger.critical("Cannot connect to Kafka — aborting")
        sys.exit(1)

    def _consume_loop(self) -> None:
        while not self._thread_shutdown.is_set():
            try:
                for msg in self._consumer:
                    if self._thread_shutdown.is_set():
                        return
                    self._handle(msg.value)
            except Exception:
                if not self._thread_shutdown.is_set():
                    logger.exception("Consumer loop error — retry in 2s")
                    time.sleep(2)

    def _handle(self, payload: dict[str, Any]) -> None:
        segment = payload.get("segment", {})
        camera  = payload.get("camera",  {})
        fp      = segment.get("file_path", "")

        if not fp or not Path(fp).exists():
            logger.warning("Invalid or missing file_path in payload")
            return

        # Collect which models are enabled for this segment
        model_types: list[ModelType] = []
        for name, cfg in payload.get("ai_models", {}).items():
            if not cfg.get("enabled", False):
                continue
            try:
                model_types.append(ModelType.from_string(name))
            except ValueError:
                logger.warning("Unknown model type: %s", name)

        if not model_types:
            return

        job = SegmentJob(
            camera_id   = camera.get("camera_id", "unknown"),
            file_path   = fp,
            timestamp   = segment.get("timestamp"),
            model_types = model_types,
        )
        try:
            self._decode_q.put(job, timeout=2.0)
        except Exception:
            logger.warning(
                "Decode queue full — dropping cam=%s", job.camera_id
            )

    # ── Decode pool ───────────────────────────────────────────────

    def _start_decode_pool(self) -> None:
        for i in range(self._cfg.decode_workers):
            p = mp.Process(
                target = _decode_entry,
                args   = (
                    i,
                    self._decode_q,
                    self._model_queues,
                    self._shm_reg_q,
                    self._cfg,
                    self._mp_shutdown,
                ),
                name   = f"Decode-{i}",
                daemon = True,
            )
            p.start()
            self._decode_procs.append(p)
            logger.info("Decode process %d started  pid=%d", i, p.pid)

    # ── Signals ───────────────────────────────────────────────────

    def _install_signal_handlers(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda s, f: self.shutdown())


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # 'spawn' required for CUDA + multiprocessing on Linux/Mac.
    # Each child process starts fresh — no inherited GPU context.
    mp.set_start_method("spawn", force=True)

    app = Application(CFG)
    try:
        app.start()
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()