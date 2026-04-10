"""
test_inference.py  —  Runs fire detection + camera tampering in parallel.

Terminal 1 — C++ producer:
    ./producer --config cameras.json --create-shm

Terminal 2 — this script:
    python3 test_inference.py \
        --engine Fire_weights.engine \
        --tamper-model model/resnet_tamper_model_v1.pth \
        --cameras 0,1,2,3 \
        --batch 8

Fire detection  → Fire_Logs/fire_log.csv  + Fire_Logs/*.mp4
Tamper detection → Tamper_Logs/tamper_log.csv + Tamper_Logs/*.mp4
"""

import argparse
import logging
import threading

from inference_worker  import InferenceWorker
from post_processor    import PostProcessor
from tampering_worker  import TamperingWorker

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--engine",       required=True,  help="Path to fire .engine file")
    p.add_argument("--tamper-model", required=True,  help="Path to resnet_tamper_model_v1.pth")
    p.add_argument("--shm",          default="/fire_detection_shm")
    p.add_argument("--cameras",      default="0",    help="Comma-separated camera IDs")
    p.add_argument("--batch",        type=int,   default=8)
    p.add_argument("--conf",         type=float, default=0.35)
    p.add_argument("--timeout",      type=float, default=400.0)
    p.add_argument("--fire-output",  default="Fire_Logs")
    p.add_argument("--tamper-output",default="Tamper_Logs")
    return p.parse_args()


def main():
    args = parse_args()
    camera_ids = [int(x.strip()) for x in args.cameras.split(",")]

    logger.info("=" * 55)
    logger.info("Fire + Tampering Detection — Full Pipeline")
    logger.info("  Engine       : %s", args.engine)
    logger.info("  Tamper model : %s", args.tamper_model)
    logger.info("  SHM          : %s", args.shm)
    logger.info("  Cameras      : %s", camera_ids)
    logger.info("  Batch        : %d", args.batch)
    logger.info("=" * 55)

    # ── Fire detection worker ─────────────────────────────────────
    fire_post = PostProcessor(
        camera_ids    = camera_ids,
        output_folder = args.fire_output,
    )
    fire_worker = InferenceWorker(
        engine_path      = args.engine,
        shm_name         = args.shm,
        camera_ids       = camera_ids,
        batch_size       = args.batch,
        confidence       = args.conf,
        batch_timeout_ms = args.timeout,
        on_detections    = fire_post.on_detections,
    )

    # ── Tampering worker ──────────────────────────────────────────
    tamper_worker = TamperingWorker(
        model_path    = args.tamper_model,
        shm_name      = args.shm,
        camera_ids    = camera_ids,
        output_folder = args.tamper_output,
    )

    # ── Start both ────────────────────────────────────────────────
    fire_worker.start()
    tamper_worker.start()

    # Tampering runs in its own thread (fire worker runs in main thread)
    tamper_thread = threading.Thread(
        target = tamper_worker.run,
        name   = "TamperingWorker",
        daemon = True,
    )
    tamper_thread.start()
    logger.info("Both workers running. Ctrl+C to stop.")

    try:
        fire_worker.run()   # blocks in main thread
    finally:
        tamper_worker.stop()
        tamper_thread.join(timeout=5.0)
        fire_post.shutdown()
        logger.info("All workers stopped.")


if __name__ == "__main__":
    main()