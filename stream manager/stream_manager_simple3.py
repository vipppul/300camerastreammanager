#!/usr/bin/env python3
"""
Production Stream Manager - Multi-Camera Concurrent Version
Optimized for NVIDIA Jetson Orin Nano / Edge Devices
"""

import os
import sys
import json
import time
import signal
import threading
import subprocess
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from kafka import KafkaProducer
from kafka.errors import KafkaError

# ============================================================================
# ⚙️ GLOBAL CONFIGURATION (CHANGE THESE VALUES)
# ============================================================================

# 1. VIDEO SEGMENT LENGTH
# How many seconds long should each video clip be? 
# Default: 10
DEFAULT_SEGMENT_DURATION = 5
# 2. VIDEO STORAGE LOCATION
# The folder where the video clips will be saved. 
# Default: './segments' (creates a folder named segments in the same directory)
DEFAULT_SEGMENT_STORAGE = './segments'

# 3. KAFKA BROKER ADDRESS
# The IP address and port of your Kafka server.
# Default: 'localhost:9092'
DEFAULT_KAFKA_BROKER = '127.0.0.1:9092'

# 4. KAFKA TOPIC
# The topic where this manager will send the video metadata.
# Default: 'video-segments'
DEFAULT_KAFKA_TOPIC = 'video-segments'

# 5. RETRY DELAY
# If a camera stream fails or disconnects, how many seconds should it wait before trying again?
# Default: 5.0
RETRY_DELAY_SECONDS = 5.0

# ----------------------------------------------------------------------------
# (Internal variable loading - it checks your environment/server first, 
# then falls back to the defaults you set above)
SEGMENT_DURATION = int(os.getenv('SEGMENT_DURATION', DEFAULT_SEGMENT_DURATION))
SEGMENT_STORAGE = os.getenv('SEGMENT_STORAGE', DEFAULT_SEGMENT_STORAGE)
KAFKA_BROKER = os.getenv('KAFKA_BROKER', DEFAULT_KAFKA_BROKER)
KAFKA_TOPIC = os.getenv('KAFKA_TOPIC', DEFAULT_KAFKA_TOPIC)


# ============================================================================
# Setup Logging
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(threadName)s] - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# Camera Worker Thread
# ============================================================================

class CameraWorker(threading.Thread):
    """
    Independent worker thread that handles a single camera stream.
    """
    def __init__(self, camera_config: Dict, producer: KafkaProducer, shutdown_event: threading.Event):
        super().__init__(name=camera_config.get('camera_id', 'UnknownCAM'))
        self.camera = camera_config
        self.producer = producer
        self.shutdown_event = shutdown_event
        self.segment_number = 0
        self.camera_id = self.camera['camera_id']

    def run(self):
        logger.info(f"🚀 Started processing loop for {self.camera.get('camera_name')}")
        
        while not self.shutdown_event.is_set():
            metadata = self.create_segment()
            
            if metadata:
                self.publish_to_kafka(metadata)
                self.segment_number += 1
            else:
                if not self.shutdown_event.is_set():
                    logger.warning(f"⚠️ [{self.camera_id}] Segment failed, retrying in {RETRY_DELAY_SECONDS}s...")
                    self.shutdown_event.wait(RETRY_DELAY_SECONDS)

        logger.info(f"🛑 Stopped processing loop for {self.camera_id}")

    def create_segment(self) -> Optional[Dict]:
        """Creates a video segment using FFmpeg and returns metadata."""
        timestamp = int(time.time())
        segment_id = f"{self.camera_id}_{timestamp}_{self.segment_number}"
        segment_path = Path(SEGMENT_STORAGE) / self.camera_id / f"{segment_id}.mp4"
        
        segment_path.parent.mkdir(parents=True, exist_ok=True)
        
        # cmd = [
        #     'ffmpeg',
        #     '-hide_banner', '-loglevel', 'error',
        #     '-rtsp_transport', 'tcp',
        #     '-i', self.camera['rtsp_url'],
        #     '-c:v', 'copy',
        #     '-c:a', 'copy',
        #     '-t', str(SEGMENT_DURATION),
        #     '-f', 'mp4',
        #     # Fragmented MP4 flags for browser playback + crash resistance
        #     '-movflags', 'empty_moov+default_base_moof+frag_keyframe',
        #     '-y',
        #     str(segment_path)
        # ]
        # cmd = [
        #         'ffmpeg',
        #         '-hide_banner', '-loglevel', 'error',
        #         '-rtsp_transport', 'tcp',
        #         '-i', self.camera['rtsp_url'],
        #         '-c:v', 'copy',
        #         '-c:a', 'aac',
        #         '-t', str(SEGMENT_DURATION),
        #         '-f', 'mp4',
        #         '-movflags', '+faststart',   # ← moov atom at front, browser can play immediately
        #         '-reset_timestamps', '1',
        #         # '-vf', 'scale=-2:480',
        #         '-y',
        #         str(segment_path)
            # ]
        # cmd = [
        #             'ffmpeg',
        # '-hide_banner', '-loglevel', 'error',
        # '-rtsp_transport', 'tcp',
        # '-i', self.camera['rtsp_url'],
        # '-c:v', 'copy',               # ⬅️ Reverted to copy
        # '-c:a', 'aac',
        # '-t', str(SEGMENT_DURATION),
        # '-f', 'mp4',
        # '-movflags', '+faststart',
        # '-reset_timestamps', '1',
        # '-y',
        # str(segment_path)
        #         ]
        # cmd = [
        #             'ffmpeg',
        # '-loglevel', 'error',
        # '-rtsp_transport', 'tcp',
        # '-i', self.camera['rtsp_url'],
        # '-c:v', 'copy',               # ⬅️ Reverted to copy
        # '-c:a', '-an',
        # '-t', str(SEGMENT_DURATION),
        # '-f', 'mp4',
        # '-movflags', '+faststart',
        # '-reset_timestamps', '1',
        # '-y',
        # str(segment_path)
        #         ]
        cmd = [
            'ffmpeg', '-hide_banner', '-loglevel', 'error',
            '-rtsp_transport', 'tcp', '-i', self.camera['rtsp_url'],
            '-c:v', 'copy',  '-an', '-t', str(SEGMENT_DURATION),
            '-f', 'mp4', '-movflags', '+faststart', '-reset_timestamps', '1',
            '-y', str(segment_path)
        ]
#         cmd = [
#     'ffmpeg',
#     '-hide_banner', '-loglevel', 'error',
#     '-rtsp_transport', 'tcp',
#     '-i', self.camera['rtsp_url'],
#     '-c:v', 'libx264',          # ⬅️ re-encode to control keyframes
#     '-preset', 'ultrafast',     # minimal CPU cost
#     '-crf', '28',               # acceptable quality, smaller file
#     '-g', '15',                 # keyframe every 15 frames = FRAME_SKIP
#     '-keyint_min', '15',        # no smaller GOPs
#     '-sc_threshold', '0',       # disable scene-change keyframes
#     '-an',                      # no audio
#     '-t', str(SEGMENT_DURATION),
#     '-f', 'mp4',
#     '-y',
#     str(segment_path)
# ]
        try:
            # We use subprocess.run but rely on the timeout to prevent hanging
            result = subprocess.run(
                cmd,
                timeout=SEGMENT_DURATION + 15,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0 and segment_path.exists():
                file_size = segment_path.stat().st_size
                logger.debug(f"✅ [{self.camera_id}] Segment {self.segment_number} created: {segment_path.name}")
                return self._build_metadata(segment_id, segment_path, file_size)
            else:
                logger.error(f"❌ [{self.camera_id}] FFmpeg failed. Code: {result.returncode}. Error: {result.stderr.strip()[:200]}")
                return None
                
        except subprocess.TimeoutExpired:
            logger.error(f"⏱️ [{self.camera_id}] FFmpeg hung and was killed (timeout).")
            return None
        except Exception as e:
            logger.error(f"❌ [{self.camera_id}] Unexpected error: {e}")
            return None

    def _build_metadata(self, segment_id: str, segment_path: Path, file_size: int) -> Dict:
        """Constructs the metadata payload for downstream AI models."""
        ai_models_metadata = {}
        for model_config in self.camera.get('ai_model_configs', []):
            if model_config.get('enabled', True):
                ai_models_metadata[model_config['model_name']] = {
                    'enabled': True,
                    'min_duration': model_config.get('min_duration', SEGMENT_DURATION),
                    'min_fps': model_config.get('min_fps', 10),
                    'min_resolution': model_config.get('min_resolution', '720p'),
                    'detection_zones': model_config.get('detection_zones', []),
                    'exclusion_zones': model_config.get('exclusion_zones', []),
                    'confidence_threshold': model_config.get('confidence_threshold', 0.5),
                    'custom_config': model_config.get('custom_config', {})
                }
        
        return {
            'camera': {
                'camera_id': self.camera_id,
                'camera_name': self.camera.get('camera_name', 'Unknown'),
                'location': self.camera.get('location', 'Unknown')
            },
            'segment': {
                'segment_id': segment_id,
                'segment_number': self.segment_number,
                'timestamp': datetime.utcnow().isoformat() + "Z",
                'duration_seconds': SEGMENT_DURATION,
                'file_path': str(segment_path.absolute()),
                'file_size_bytes': file_size
            },
            'stream': {
                'codec': self.camera.get('codec', 'H264'),
                'resolution': self.camera.get('resolution', '1920x1080'),
                'fps': self.camera.get('fps', 25),
                'bitrate_kbps': self.camera.get('bitrate', 4096)
            },
            'ai_models': ai_models_metadata,
            'processing': {
                'mode': 'passthrough',
                'device': 'jetson-orin-nano',
                'created_at': datetime.utcnow().isoformat() + "Z"
            }
        }

    def publish_to_kafka(self, metadata: Dict) -> bool:
        """Publishes the generated metadata to the shared Kafka topic."""
        try:
            future = self.producer.send(
                KAFKA_TOPIC,
                value=metadata,
                key=self.camera_id.encode('utf-8')
            )
            future.get(timeout=3)
            logger.info(f"📤 [{self.camera_id}] Published segment {self.segment_number} to Kafka")
            return True
        except Exception as e:
            logger.error(f"❌ [{self.camera_id}] Kafka publish error: {e}")
            return False

# ============================================================================
# Main Orchestrator
# ============================================================================

class MultiStreamManager:
    def __init__(self, config_file: str):
        self.config_file = config_file
        self.producer = None
        self.workers: List[CameraWorker] = []
        self.shutdown_event = threading.Event()
        
        Path(SEGMENT_STORAGE).mkdir(parents=True, exist_ok=True)
        
        logger.info("=" * 60)
        logger.info("Production Multi-Stream Manager Initializing...")
        logger.info("=" * 60)

    def load_configs(self) -> List[Dict]:
        try:
            with open(self.config_file, 'r') as f:
                data = json.load(f)
            
            configs = data if isinstance(data, list) else [data]
            logger.info(f"✅ Loaded {len(configs)} camera configuration(s)")
            return configs
        except Exception as e:
            logger.error(f"❌ Failed to load config {self.config_file}: {e}")
            sys.exit(1)

    def connect_kafka(self):
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8'),
                compression_type='lz4',
                retries=5
            )
            logger.info(f"✅ Connected to Kafka at {KAFKA_BROKER}")
        except Exception as e:
            logger.error(f"❌ Kafka connection failed: {e}")
            sys.exit(1)

    def run(self):
        camera_configs = self.load_configs()
        self.connect_kafka()
        
        signal.signal(signal.SIGINT, self.handle_shutdown)
        signal.signal(signal.SIGTERM, self.handle_shutdown)
        
        logger.info(f"🚀 Spawning {len(camera_configs)} worker threads...")
        
        for config in camera_configs:
            worker = CameraWorker(config, self.producer, self.shutdown_event)
            worker.daemon = False 
            worker.start()
            self.workers.append(worker)
            
        try:
            while not self.shutdown_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            self.handle_shutdown(None, None)

    def handle_shutdown(self, signum, frame):
        if self.shutdown_event.is_set():
            return 
            
        logger.info("\n🛑 Shutdown signal received! Waiting for current segments to finish (up to 10s)...")
        self.shutdown_event.set()
        
        for worker in self.workers:
            worker.join(timeout=SEGMENT_DURATION + 5)
            
        if self.producer:
            logger.info("🧹 Flushing final Kafka messages...")
            self.producer.flush()
            self.producer.close()
            
        logger.info("✅ Clean shutdown complete. Exiting.")
        sys.exit(0)

# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python stream_manager_prod.py camera_config.json")
        sys.exit(1)
        
    config_path = sys.argv[1]
    manager = MultiStreamManager(config_path)
    manager.run()