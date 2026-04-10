"""
test_shm_reader.py  —  Quick smoke test for ShmReader against the live C++ producer.

Run this AFTER the C++ producer is already running:
    ./producer --config cameras.json --create-shm

Then in another terminal:
    python3 test_shm_reader.py --shm /fire_detection_shm --cameras 0,1,2,3

Expected output:
    [INFO] SHM attached successfully | size=703.1 MB | monitoring 4 / 300 cameras
    [INFO] Camera 0: restored to ACTIVE
    [INFO] Batch #1 | 4 frames | latencies: min=12ms avg=18ms max=24ms
    ...
"""

import argparse
import logging
import sys
import time

import numpy as np

from shm_reader import ShmReader, SlotReaderState   # ← fixed (was: from test_shm_reader)

logging.basicConfig(
    level=logging.DEBUG,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--shm",     default="/fire_detection_shm",
                   help="POSIX SHM name (default: /fire_detection_shm)")
    p.add_argument("--cameras", default="0,1,2,3",
                   help="Comma-separated camera IDs to monitor (default: 0,1,2,3)")
    p.add_argument("--batch",   type=int, default=4,
                   help="Batch size (default: 4)")
    p.add_argument("--count",   type=int, default=20,
                   help="How many batches to collect before exiting (default: 20)")
    p.add_argument("--timeout", type=float, default=200.0,
                   help="collect_batch timeout in ms (default: 200)")
    return p.parse_args()


def main():
    args = parse_args()
    camera_ids = [int(x.strip()) for x in args.cameras.split(",")]

    logger.info("Starting SHM reader test")
    logger.info("  SHM name   : %s", args.shm)
    logger.info("  Cameras    : %s", camera_ids)
    logger.info("  Batch size : %d", args.batch)
    logger.info("  Batches    : %d", args.count)

    reader = ShmReader(
        shm_name           = args.shm,
        camera_ids         = camera_ids,
        batch_size         = args.batch,
        stale_threshold_ms = 500.0,
        max_miss_count     = 5,
    )

    if not reader.open():
        logger.error("Failed to open SHM — is the C++ producer running?")
        sys.exit(1)

    # ── Collect batches ───────────────────────────────────────────
    batches_received = 0
    total_frames     = 0
    start_time       = time.monotonic()

    try:
        while batches_received < args.count:
            batch = reader.collect_batch(timeout_ms=args.timeout, min_frames=1)

            if batch is None:
                logger.warning("No frames in %.0f ms timeout — all cameras stale?", args.timeout)
                reader.log_summary()
                continue

            batches_received += 1
            total_frames     += batch.size
            now_us            = int(time.time() * 1_000_000)

            # Compute per-frame latencies
            latencies_ms = [
                (now_us - f.capture_ts_us) / 1000.0
                for f in batch.frames
            ]

            logger.info(
                "Batch #%d | %d frames | cameras=%s | "
                "latency: min=%.0f ms  avg=%.0f ms  max=%.0f ms",
                batches_received,
                batch.size,
                [f.camera_id for f in batch.frames],
                min(latencies_ms),
                sum(latencies_ms) / len(latencies_ms),
                max(latencies_ms),
            )

            # ── Sanity-check the frame data ───────────────────────
            for fr in batch.frames:
                assert fr.frame.shape == (640, 640, 3), \
                    f"Camera {fr.camera_id}: wrong shape {fr.frame.shape}"
                assert fr.frame.dtype == np.uint8, \
                    f"Camera {fr.camera_id}: wrong dtype {fr.frame.dtype}"

                mean_val = fr.frame.mean()
                if mean_val < 1.0:
                    logger.warning(
                        "Camera %d: frame looks all-black (mean=%.2f) — "
                        "producer may not have written yet",
                        fr.camera_id, mean_val,
                    )
                else:
                    logger.debug("Camera %d: frame OK (mean pixel=%.1f)", fr.camera_id, mean_val)

            # Print camera health every 5 batches
            if batches_received % 5 == 0:
                reader.log_summary()

    except KeyboardInterrupt:
        logger.info("Interrupted by user")

    # ── Final report ──────────────────────────────────────────────
    elapsed = time.monotonic() - start_time
    logger.info("─" * 60)
    logger.info("Test complete")
    logger.info("  Batches received : %d", batches_received)
    logger.info("  Total frames     : %d", total_frames)
    logger.info("  Elapsed          : %.1f s", elapsed)
    logger.info("  Throughput       : %.1f frames/sec", total_frames / elapsed if elapsed else 0)
    logger.info("")

    statuses = reader.get_camera_statuses()
    logger.info("Per-camera final status:")
    for cam_id, s in sorted(statuses.items()):
        logger.info(
            "  Camera %3d | %-8s | miss=%d | age=%s ms | seq=%s | "
            "shm_written=%s | producer=%s",
            cam_id,
            s["reader_state"],
            s["miss_count"],
            s["last_frame_age_ms"],
            s["shm_write_seq"],
            s["shm_frames_written"],
            s["producer_status"],
        )

    reader.close()


if __name__ == "__main__":
    main()
