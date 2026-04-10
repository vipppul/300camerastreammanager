"""
shm_reader.py  —  Python shared memory reader for the C++ fire-detection producer.

Reads RGB frames written by the C++ CameraWorkerManager via POSIX shared memory.
Implements the seqlock read protocol, per-camera staleness tracking, and batch assembly.

Usage:
    reader = ShmReader(
        shm_name    = "/fire_detection_shm",
        camera_ids  = list(range(20)),
        batch_size  = 8,
    )
    if not reader.open():
        sys.exit(1)

    while True:
        batch = reader.collect_batch(timeout_ms=100)
        if batch:
            run_inference(batch)   # your TensorRT call

    reader.close()
"""

import mmap
import os
import struct
import time
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
#  Constants  —  must match shm_layout.h exactly
# ══════════════════════════════════════════════════════════════════

# ⚠️  BUG IN shm_layout.h: 0xF1RED3TECT2025 contains non-hex chars (R, T, C).
#    It will not compile. Fix it in C++ to a valid literal, e.g.:
#        constexpr uint64_t SHM_MAGIC_NUMBER = 0xF17ED37EC72025ULL;
#    Then update SHM_MAGIC below to match.
#    For now we log the value but don't hard-fail on magic mismatch.
SHM_MAGIC    = 0xF17ED37EC72025   # placeholder — sync with whatever you fix C++ to
SHM_VERSION  = 1

FRAME_WIDTH    = 640
FRAME_HEIGHT   = 640
FRAME_CHANNELS = 3
FRAME_SIZE     = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS   # 1,228,800 bytes

GLOBAL_HEADER_SIZE = 256    # sizeof(ShmGlobalHeader)
SLOT_HEADER_SIZE   = 256    # sizeof(CameraSlotHeader)
SLOT_SIZE          = SLOT_HEADER_SIZE + 2 * FRAME_SIZE          # 2,457,856 bytes

# ── Slot header field offsets (byte offset within the slot, i.e. from slot start) ──
# These are the CameraSlotHeader fields from shm_layout.h
_OFF_CAMERA_ID      = 0    # uint32
_OFF_STATUS         = 4    # uint8   (CameraStatus enum)
_OFF_ACTIVE_BUFFER  = 5    # uint8   (0 or 1)
# 2 bytes _pad1 at offset 6
_OFF_WRITE_SEQ      = 8    # uint64  seqlock counter (even=stable, odd=writing)
_OFF_READ_SEQ       = 16   # uint64  (written by consumer — optional, we don't use it)
_OFF_CAPTURE_TS     = 24   # uint64  microseconds since epoch, when frame was captured
_OFF_WRITE_TS       = 32   # uint64  microseconds since epoch, when frame was written
_OFF_FRAME_WIDTH    = 40   # uint32
_OFF_FRAME_HEIGHT   = 44   # uint32
_OFF_SOURCE_FPS     = 48   # uint32
_OFF_TARGET_FPS     = 52   # uint32
_OFF_HEARTBEAT_US   = 56   # uint64  last producer heartbeat
_OFF_FRAMES_READ    = 64   # uint64
_OFF_FRAMES_DECODED = 72   # uint64
_OFF_FRAMES_WRITTEN = 80   # uint64
_OFF_TOTAL_ERRORS   = 88   # uint64

# Frame buffer offsets relative to slot start
_BUF0_OFFSET = SLOT_HEADER_SIZE                    # 256
_BUF1_OFFSET = SLOT_HEADER_SIZE + FRAME_SIZE       # 256 + 1,228,800


# ══════════════════════════════════════════════════════════════════
#  Enums
# ══════════════════════════════════════════════════════════════════

class ProducerStatus(IntEnum):
    """Matches CameraStatus enum in shm_layout.h."""
    INACTIVE     = 0
    ACTIVE       = 1
    ERROR        = 2
    RECONNECTING = 3
    STARTING     = 4


class SlotReaderState(IntEnum):
    """Reader-side per-camera health state (independent of producer status)."""
    ACTIVE = 0   # fresh frames arriving normally
    STALE  = 1   # no new frame for > stale_threshold_ms; still trying
    CLOSED = 2   # miss_count hit the limit; flagged — but still polling


# ══════════════════════════════════════════════════════════════════
#  Data classes
# ══════════════════════════════════════════════════════════════════

@dataclass
class _CameraSlotState:
    """Internal per-camera tracking state."""
    camera_id:       int
    last_write_seq:  int   = 0      # last write_sequence we successfully read
    last_frame_time: float = 0.0    # time.monotonic() when we last got a frame
    miss_count:      int   = 0      # consecutive stale polls
    reader_state:    SlotReaderState = SlotReaderState.STALE  # starts STALE until first frame


@dataclass
class FrameResult:
    """A single decoded frame returned from the reader."""
    camera_id:          int
    frame:              np.ndarray   # shape (640, 640, 3), dtype=uint8, RGB
    capture_ts_us:      int          # microseconds since epoch (from C++ producer)
    received_at:        float        # time.monotonic() when this reader read it


@dataclass
class FrameBatch:
    """A collection of frames ready for GPU inference."""
    frames:       List[FrameResult] = field(default_factory=list)
    assembled_at: float = 0.0

    @property
    def size(self) -> int:
        return len(self.frames)

    def as_numpy_batch(self) -> np.ndarray:
        """
        Stack frames into a single (N, H, W, C) uint8 array.
        This is what you feed into your TensorRT pre-processing step.
        """
        return np.stack([f.frame for f in self.frames], axis=0)


# ══════════════════════════════════════════════════════════════════
#  ShmReader
# ══════════════════════════════════════════════════════════════════

class ShmReader:
    """
    Attaches (read-only) to the POSIX shared memory segment written by the
    C++ producer and reads frames using the seqlock protocol.

    Staleness policy:
        - A camera that hasn't produced a new frame for `stale_threshold_ms`
          is marked STALE and skipped for batch assembly.
        - After `max_miss_count` consecutive stale polls, it is marked CLOSED
          and a warning is logged.
        - Both STALE and CLOSED cameras are still polled every cycle —
          if a new frame shows up, the camera is immediately restored to ACTIVE
          and miss_count is reset to 0.
    """

    def __init__(
        self,
        shm_name:          str,
        camera_ids:        List[int],
        batch_size:        int   = 8,
        stale_threshold_ms: float = 500.0,
        max_miss_count:    int   = 5,
    ):
        """
        Args:
            shm_name:           POSIX SHM name, e.g. "/fire_detection_shm"
            camera_ids:         Which camera slot indices to monitor.
            batch_size:         Target frames per batch for inference.
            stale_threshold_ms: No-new-frame window before marking a camera stale.
            max_miss_count:     Stale polls before marking a camera CLOSED.
        """
        self._shm_name           = shm_name
        self._camera_ids         = list(camera_ids)
        self._batch_size         = batch_size
        self._stale_threshold_s  = stale_threshold_ms / 1000.0
        self._max_miss_count     = max_miss_count

        self._mm:       Optional[mmap.mmap] = None
        self._fd:       Optional[int]       = None
        self._shm_size: int                 = 0
        self._num_slots: int                = 0

        # Per-camera tracking, keyed by camera_id
        self._states: Dict[int, _CameraSlotState] = {
            cid: _CameraSlotState(camera_id=cid)
            for cid in self._camera_ids
        }

    # ── Context manager ───────────────────────────────────────────

    def __enter__(self) -> "ShmReader":
        if not self.open():
            raise RuntimeError(f"Failed to open SHM '{self._shm_name}'")
        return self

    def __exit__(self, *_):
        self.close()

    # ── Open / close ──────────────────────────────────────────────

    def open(self) -> bool:
        """
        Open and validate the shared memory segment.
        Returns True on success, False on any failure.
        """
        # On Linux, POSIX shm lives under /dev/shm/
        dev_path = "/dev/shm/" + self._shm_name.lstrip("/")

        try:
            self._fd = os.open(dev_path, os.O_RDONLY)
        except OSError as exc:
            logger.error("Cannot open SHM '%s' at %s: %s", self._shm_name, dev_path, exc)
            return False

        stat = os.fstat(self._fd)
        self._shm_size = stat.st_size

        if self._shm_size < GLOBAL_HEADER_SIZE:
            logger.error("SHM is too small: %d bytes (need at least %d)",
                         self._shm_size, GLOBAL_HEADER_SIZE)
            self._cleanup_fd()
            return False

        try:
            self._mm = mmap.mmap(self._fd, self._shm_size, access=mmap.ACCESS_READ)
        except OSError as exc:
            logger.error("mmap failed for '%s': %s", self._shm_name, exc)
            self._cleanup_fd()
            return False

        # Validate global header
        # Layout: magic(Q) version(I) num_slots(I) width(I) height(I) creation_ts(Q)
        magic, version, num_slots, width, height, creation_ts_us = struct.unpack_from(
            "<QIIIIQ", self._mm, 0
        )

        logger.info(
            "SHM global header | magic=0x%X | version=%d | slots=%d | "
            "resolution=%dx%d | created=%s",
            magic, version, num_slots, width, height,
            _us_to_str(creation_ts_us),
        )

        # ⚠️ Magic check is soft until you fix the C++ constant
        if magic != SHM_MAGIC:
            logger.warning(
                "SHM magic mismatch: got 0x%X, expected 0x%X. "
                "Fix SHM_MAGIC_NUMBER in shm_layout.h — continuing anyway.",
                magic, SHM_MAGIC,
            )

        if version != SHM_VERSION:
            logger.error("SHM version mismatch: got %d, expected %d", version, SHM_VERSION)
            self.close()
            return False

        self._num_slots = num_slots

        # Validate all requested camera IDs are in range
        bad = [cid for cid in self._camera_ids if cid >= num_slots]
        if bad:
            logger.error("Camera IDs out of range (num_slots=%d): %s", num_slots, bad)
            self.close()
            return False

        # Validate the SHM is big enough for the claimed slot count
        required = GLOBAL_HEADER_SIZE + num_slots * SLOT_SIZE
        if self._shm_size < required:
            logger.error(
                "SHM too small for %d slots: have %d bytes, need %d",
                num_slots, self._shm_size, required,
            )
            self.close()
            return False

        logger.info(
            "SHM attached successfully | size=%.1f MB | "
            "monitoring %d / %d cameras",
            self._shm_size / (1024 * 1024),
            len(self._camera_ids),
            num_slots,
        )
        return True

    def close(self):
        """Unmap and close shared memory. Safe to call multiple times."""
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        self._cleanup_fd()
        logger.info("SHM reader closed")

    def _cleanup_fd(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    # ── Low-level reads ───────────────────────────────────────────

    def _slot_base(self, camera_id: int) -> int:
        """Byte offset of camera_id's slot within the mmap."""
        return GLOBAL_HEADER_SIZE + camera_id * SLOT_SIZE

    def _read_u8(self, base: int, off: int) -> int:
        return struct.unpack_from("B", self._mm, base + off)[0]

    def _read_u64(self, base: int, off: int) -> int:
        return struct.unpack_from("<Q", self._mm, base + off)[0]

    def _copy_frame(self, slot_base: int, buf_idx: int) -> np.ndarray:
        """
        Copy frame bytes out of the mmap into an owned numpy array.

        We MUST .copy() — the underlying mmap memory is being written by
        the C++ producer and we cannot hold a live view of it.
        """
        buf_off = slot_base + (_BUF0_OFFSET if buf_idx == 0 else _BUF1_OFFSET)
        flat = np.frombuffer(self._mm, dtype=np.uint8, count=FRAME_SIZE, offset=buf_off)
        return flat.reshape((FRAME_HEIGHT, FRAME_WIDTH, FRAME_CHANNELS)).copy()

    # ── Seqlock read protocol ─────────────────────────────────────

    def _read_frame_seqlock(self, slot_base: int, cam_id: int) -> Optional[np.ndarray]:
        """
        Read a frame using the seqlock protocol that matches camera_worker.cpp.

        C++ write protocol (writeFrameToSlot):
          1. fetch_add(write_sequence, 1)  →  sequence goes ODD  (write begins)
          2. memcpy frame data to inactive buffer
          3. update capture_timestamp_us
          4. flip active_buffer
          5. fetch_add(write_sequence, 1)  →  sequence goes EVEN  (write done)

        Python read protocol (here):
          1. Read write_sequence. If ODD → writer is active, spin.
          2. Read active_buffer.
          3. Copy frame from that buffer.
          4. Re-read write_sequence.
          5. If sequence changed or is ODD → torn read, retry.
        """
        MAX_RETRIES = 5
        SPIN_SLEEP_S = 0.0001  # 100 µs spin between retries

        for attempt in range(MAX_RETRIES):
            seq_before = self._read_u64(slot_base, _OFF_WRITE_SEQ)

            # Writer is mid-write — spin briefly
            if seq_before & 1:
                time.sleep(SPIN_SLEEP_S)
                continue

            active_buf = self._read_u8(slot_base, _OFF_ACTIVE_BUFFER)
            if active_buf > 1:
                logger.warning("Camera %d: invalid active_buffer=%d", cam_id, active_buf)
                return None

            frame = self._copy_frame(slot_base, active_buf)

            seq_after = self._read_u64(slot_base, _OFF_WRITE_SEQ)

            # Clean read: sequence unchanged and still even
            if seq_before == seq_after and not (seq_after & 1):
                return frame

            logger.debug(
                "Camera %d: seqlock torn read (attempt %d): seq %d → %d",
                cam_id, attempt + 1, seq_before, seq_after,
            )

        logger.warning("Camera %d: seqlock failed after %d retries — skipping frame",
                       cam_id, MAX_RETRIES)
        return None

    # ── Per-camera poll ───────────────────────────────────────────

    def _poll_one(self, cam_id: int, now: float) -> Optional[FrameResult]:
        """
        Check one camera slot for a new frame.

        - If write_sequence unchanged  → no new frame → check staleness.
        - If write_sequence changed    → read with seqlock → validate age → return.
        - Always updates miss_count / reader_state regardless of result.

        Returns FrameResult on success, None otherwise.
        """
        state = self._states[cam_id]
        base  = self._slot_base(cam_id)

        current_seq = self._read_u64(base, _OFF_WRITE_SEQ)

        # ── No new frame ──────────────────────────────────────────
        if current_seq == state.last_write_seq:
            # Only trigger staleness check if we've had at least one frame before
            if state.last_frame_time > 0:
                elapsed = now - state.last_frame_time
                if elapsed > self._stale_threshold_s:
                    self._record_miss(state, cam_id, now)
            return None

        # ── New frame available — read it ─────────────────────────
        frame = self._read_frame_seqlock(base, cam_id)
        if frame is None:
            # Seqlock retries exhausted — don't advance sequence,
            # we'll try again next poll cycle
            return None

        # Check frame age against wall clock
        capture_ts_us = self._read_u64(base, _OFF_CAPTURE_TS)
        now_us        = int(time.time() * 1_000_000)
        age_ms        = (now_us - capture_ts_us) / 1000.0

        if age_ms > self._stale_threshold_s * 1000:
            # Frame is too old — producer was behind.
            # Still advance sequence so we don't keep reading this frame.
            logger.debug("Camera %d: skipping stale frame (age=%.0f ms)", cam_id, age_ms)
            state.last_write_seq = current_seq
            return None

        # ── Good frame ────────────────────────────────────────────
        state.last_write_seq  = current_seq
        state.last_frame_time = now
        state.miss_count      = 0

        if state.reader_state != SlotReaderState.ACTIVE:
            logger.info(
                "Camera %d: restored to ACTIVE (was %s, miss_count was %d)",
                cam_id, state.reader_state.name, state.miss_count,
            )
            state.reader_state = SlotReaderState.ACTIVE

        return FrameResult(
            camera_id     = cam_id,
            frame         = frame,
            capture_ts_us = capture_ts_us,
            received_at   = now,
        )

    def _record_miss(self, state: _CameraSlotState, cam_id: int, now: float):
        """
        Called when a camera has no new frame beyond stale_threshold_ms.

        miss_count is a CONSECUTIVE counter — it resets the moment any
        new frame arrives. CLOSED cameras are still polled; they recover
        automatically if the C++ producer reconnects.
        """
        state.miss_count += 1

        if state.miss_count >= self._max_miss_count:
            if state.reader_state != SlotReaderState.CLOSED:
                state.reader_state = SlotReaderState.CLOSED
                logger.warning(
                    "Camera %d: marked CLOSED — %d consecutive misses, "
                    "no frame for %.1f s. Will keep polling.",
                    cam_id,
                    state.miss_count,
                    now - state.last_frame_time,
                )
        elif state.reader_state == SlotReaderState.ACTIVE:
            state.reader_state = SlotReaderState.STALE
            logger.info(
                "Camera %d: marked STALE — miss #%d (%.0f ms since last frame)",
                cam_id,
                state.miss_count,
                (now - state.last_frame_time) * 1000,
            )

    # ── Batch assembly ────────────────────────────────────────────

    def collect_batch(
        self,
        timeout_ms: float = 100.0,
        min_frames:  int  = 1,
    ) -> Optional[FrameBatch]:
        """
        Poll all cameras repeatedly until `batch_size` frames are collected
        or `timeout_ms` elapses.

        STALE and CLOSED cameras are still polled every cycle — if they
        produce a new frame, it's included in the batch and the camera
        is restored to ACTIVE.

        Args:
            timeout_ms:  How long to wait before giving up and returning
                         whatever was collected so far.
            min_frames:  Minimum frames to return a batch.
                         If not reached by timeout, returns None.

        Returns:
            FrameBatch with 1..batch_size frames, or None if nothing collected.
        """
        assert self._mm is not None, "ShmReader.open() was not called"

        batch    = FrameBatch(assembled_at=time.monotonic())
        deadline = time.monotonic() + timeout_ms / 1000.0

        while True:
            now = time.monotonic()

            # ── Single pass over all cameras ──────────────────────
            for cam_id in self._camera_ids:
                result = self._poll_one(cam_id, now)
                if result is not None:
                    batch.frames.append(result)
                    if len(batch.frames) >= self._batch_size:
                        return batch   # full batch — return immediately

            # ── Check deadline ────────────────────────────────────
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                break

            # If we have enough frames and time is almost up, return early
            if len(batch.frames) >= min_frames and remaining_s < 0.005:
                break

            # Brief sleep to avoid busy-spin when cameras are slow
            # Sleep at most half of remaining time, max 2ms
            sleep_s = min(remaining_s * 0.5, 0.002)
            time.sleep(sleep_s)

        return batch if len(batch.frames) >= min_frames else None

    # ── Status / diagnostics ──────────────────────────────────────

    def get_camera_statuses(self) -> Dict[int, dict]:
        """
        Returns a snapshot of all camera states. Useful for the orchestrator's
        health endpoint.
        """
        now    = time.monotonic()
        result = {}

        for cam_id, state in self._states.items():
            if self._mm is not None:
                base             = self._slot_base(cam_id)
                producer_status  = self._read_u8(base, _OFF_STATUS)
                write_seq        = self._read_u64(base, _OFF_WRITE_SEQ)
                heartbeat_us     = self._read_u64(base, _OFF_HEARTBEAT_US)
                frames_written   = self._read_u64(base, _OFF_FRAMES_WRITTEN)
            else:
                producer_status  = -1
                write_seq        = -1
                heartbeat_us     = 0
                frames_written   = 0

            age_ms = (now - state.last_frame_time) * 1000 if state.last_frame_time else None

            result[cam_id] = {
                "reader_state":      state.reader_state.name,
                "miss_count":        state.miss_count,
                "last_frame_age_ms": round(age_ms, 1) if age_ms is not None else None,
                "last_write_seq":    state.last_write_seq,
                "shm_write_seq":     write_seq,
                "shm_frames_written": frames_written,
                "producer_status":   ProducerStatus(producer_status).name
                                     if 0 <= producer_status <= 4 else f"UNKNOWN({producer_status})",
                "producer_heartbeat": _us_to_str(heartbeat_us) if heartbeat_us else "never",
            }

        return result

    def get_active_count(self) -> int:
        """How many cameras are currently producing frames."""
        return sum(1 for s in self._states.values()
                   if s.reader_state == SlotReaderState.ACTIVE)

    def get_stale_count(self) -> int:
        return sum(1 for s in self._states.values()
                   if s.reader_state == SlotReaderState.STALE)

    def get_closed_count(self) -> int:
        return sum(1 for s in self._states.values()
                   if s.reader_state == SlotReaderState.CLOSED)

    def reset_camera(self, cam_id: int):
        """
        Manually reset a camera's miss count and state back to STALE
        (it will go ACTIVE on next successful frame read).
        Useful if you know a camera has been reconnected externally.
        """
        if cam_id not in self._states:
            logger.warning("reset_camera: camera %d not tracked", cam_id)
            return
        s = self._states[cam_id]
        s.miss_count    = 0
        s.reader_state  = SlotReaderState.STALE
        logger.info("Camera %d: state manually reset to STALE", cam_id)

    def log_summary(self):
        """Log a one-line health summary. Call from your monitoring loop."""
        logger.info(
            "SHM reader | active=%d  stale=%d  closed=%d  / total=%d cameras",
            self.get_active_count(),
            self.get_stale_count(),
            self.get_closed_count(),
            len(self._camera_ids),
        )


# ══════════════════════════════════════════════════════════════════
#  Utility
# ══════════════════════════════════════════════════════════════════

def _us_to_str(us: int) -> str:
    """Convert microseconds-since-epoch to a readable string."""
    import datetime
    if us == 0:
        return "0"
    dt = datetime.datetime.fromtimestamp(us / 1_000_000)
    return dt.strftime("%H:%M:%S.%f")[:-3]   # HH:MM:SS.mmm
