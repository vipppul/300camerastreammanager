import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from datetime import datetime
import csv
import os
import threading
import queue
import time
import numpy as np
import subprocess
import logging
from typing import Tuple, Optional
import cv2
import torch  
import uuid
import os     
import json   
# kafka import
from kafka import KafkaProducer 
from kafka.errors import NoBrokersAvailable
# -----------------------------
# GLOBAL CONFIGURATION (CHANGE THESE FOR DEPLOYMENT)
# -----------------------------
# NOTE: The following are globals by design for convenience and to match your original script.
# Each global below has a comment explaining its purpose.

# --- MODIFICATION: Define rectangles [x1, y1, x2, y2] to ignore. ---
# This prevents tracking static timestamps or logos.
# You MUST adjust these coordinates for your camera feed.
# (0,0) is the top-left corner.
# IGNORE_REGIONS = [
#     (0, 0, 1280, 130),     # Full top strip (Status + Date/Time)
#     (650, 640, 1280, 720)  # Bottom-right text: "Gate 1 Entrance Area"
# ]


# # Camera / Stream
# CAMERA_ID = "CAM-1"  # Unique identifier for camera used in logs and filenames
# VIDEO_PATH = r"rtsp://admin:abcd1234@192.168.29.252:554/Streaming/Channels/1"  # RTSP stream, filename, or 0 for webcam

# # Frame sizing for processing & saved videos
# FRAME_WIDTH = 1280   # target width to resize frames
# FRAME_HEIGHT = 720   # target height to resize frames

# # Analytics metadata
# ANALYTICS_NAME = "Camera Tampering Detection"  # Human-readable analytics name for CSV (metadata)

# # Detection switches
# ENABLE_MOTION_DETECTION = True  # Master switch: motion-based optical flow enabled/disabled
# SHOW_MOTION_FEATURES = True     # Visual overlay of optical-flow points/lines during display

# # AI model
# MODEL_PATH = r"resnet_tamper_model_v1.pth"  # Path to .pth model file

# # Optical flow / adaptation timers
# WAIT_TIME = 5            # seconds: initial delay before setting reference AND adaptation persistence time
# REF_UPDATE_INTERVAL = 120    # seconds: periodic refresh of reference image to adapt to slow scene changes

# # Sensitivity thresholds
# POINT_MOVE_THRESHOLD = 10    # pixels: single point movement threshold to be considered "moved"
# move_percent_threshold = 70  # percent: percent of tracked points that must move to consider scene tampered
# move_percent_threshold = move_percent_threshold / 100.0  # convert to decimal (global used in set_reference)

# # Feature detection and LK optical flow params (technical)
# # --- MODIFICATION: Increased minDistance from 20 to 40 to spread features apart ---
# FEATURE_PARAMS = dict(
#     maxCorners=200,
#     qualityLevel=0.25,
#     minDistance=45,
#     blockSize=7
# )
# LK_PARAMS = dict(
#     winSize=(21, 21),
#     maxLevel=3,
#     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)
# )

# --- 4. Load Configs from JSON ---
# ... (existing JSON config loading) ...

# --- NEW: 5. Load Kafka & Event IDs from Environment ---
# Kafka settings
KAFKA_BROKERS = os.environ.get("KAFKA_BROKERS", "127.0.0.1:9092")
KAFKA_TOPIC_PREFIX = os.environ.get("KAFKA_TOPIC_PREFIX", "vms")

# IDs needed for events (matching your consumer/seeder)
# --- UPDATED: Load IDs from Environment Variables ---
# These are passed by launch5.py
CUSTOMER_ID = os.environ.get("CUSTOMER_ID")
EDGE_SERVER_ID = os.environ.get("EDGE_SERVER_ID")
SITE_NAME = os.environ.get("SITE_NAME", "Unknown Site")

# Validation: Stop script if IDs are missing
if not CUSTOMER_ID or not EDGE_SERVER_ID:
    logging.error("CRITICAL: CUSTOMER_ID or EDGE_SERVER_ID missing. Check launch5.py env passing.")

# Check if required IDs are set
if not CUSTOMER_ID or not EDGE_SERVER_ID:
    logging.warning("CUSTOMER_ID or EDGE_SERVER_ID is not set in environment.")
    # You might want to exit here if these are strictly required
    # sys.exit("Missing required environment variables.")

# Feature detection (Still hardcoded...)
# ... (rest of config) ...
# # Output / persistence
# CSV_FILE_PATH = r"webcam_tamper_log.csv"  # CSV log path for tamper events
# VIDEO_SAVE_DIR = r"tamper_videos"        # directory to save recorded video clips
# VIDEO_FPS = 15.0                         # FPS for saved video clips

# # Reader thread and frame queue sizes
# FRAME_QUEUE_MAXSIZE = 1  # small buffer: keep latest frame only
# -----------------------------
# GLOBAL CONFIGURATION (LOADED FROM ENV OR DEFAULTS)
# -----------------------------
# NOTE: This script is designed to be run by an orchestrator.
# It reads configuration from environment variables.
# The hardcoded values below are DEFAULTS used only if variables are not set.

# 1. Load Model Config from Environment
model_config_str = os.environ.get("MODEL_CONFIG")

model_config = {}
if model_config_str:
    try:
        model_config = json.loads(model_config_str)
        print(f"Loaded MODEL_CONFIG: {model_config}")
    except json.JSONDecodeError:
        print(f"Warning: Could not decode MODEL_CONFIG JSON: {model_config_str}")

# 2. Get 'custom_config' from the model config
# This is where you can pass any custom variable from the server.
custom_config = model_config.get("custom_config", {})

# 3. Set Variables
# Camera / Stream
# Fetches from environment, or uses your original default
CAMERA_ID = os.environ.get("CAMERA_ID")
VIDEO_PATH = os.environ.get("VIDEO_PATH")

# Frame sizing (Still hardcoded, but you could add to custom_config)
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Analytics metadata (Still hardcoded)
ANALYTICS_NAME = "Camera Tampering Detection"

# Detection switches (Still hardcoded)
ENABLE_MOTION_DETECTION = True
SHOW_MOTION_FEATURES = True
TAMPER_CONFIRMATION_DELAY = 3

# AI model (Still hardcoded, as this is a local file path)
MODEL_PATH = "model/resnet_tamper_model_v1.pth"

# 4. Load Configs from JSON
# LOAD IGNORE_REGIONS from custom_config
# To use this, your server's JSON for this model should look like:
# "custom_config": {
#   "ignore_regions": [ [0, 0, 1280, 130], [650, 640, 1280, 720] ]
# }
DEFAULT_IGNORE_REGIONS = [
    (0, 0, 1280, 130),      # Full top strip (Status + Date/Time)
    (650, 640, 1280, 720)   # Bottom-right text: "Gate 1 Entrance Area"
]
# Get from custom_config, or use the default
ignore_list = custom_config.get("ignore_regions", DEFAULT_IGNORE_REGIONS)
# Ensure they are tuples (JSON sends lists, but OpenCV might need tuples)
IGNORE_REGIONS = [tuple(region) for region in ignore_list]


# LOAD TIMERS from custom_config
# "custom_config": { "wait_time": 5, "ref_update_interval": 120 }
WAIT_TIME = custom_config.get("wait_time", 6)
REF_UPDATE_INTERVAL = custom_config.get("ref_update_interval", 30)

# LOAD SENSITIVITY from model_config
# We will use the 'confidence_threshold' from the main JSON
# (e.g., 0.7) and convert it to your script's percentage (70).
# If not present, we check custom_config, then use your default.

if model_config.get("confidence_threshold") is not None:
    # Convert 0.7 from JSON -> 70.0 for your script
    move_percent_threshold = model_config.get("confidence_threshold") * 100.0
else:
    # Fallback to custom_config or default
    move_percent_threshold = custom_config.get("move_percent_threshold", 93)

POINT_MOVE_THRESHOLD = custom_config.get("point_move_threshold", 30)
move_percent_threshold = move_percent_threshold / 100.0  # convert to decimal (global used in set_reference)


# Feature detection (Still hardcoded, but could be moved to custom_config)
# --- MODIFICATION: Increased maxCorners and decreased qualityLevel ---
FEATURE_PARAMS = dict(
    maxCorners=500,       # <-- INCREASED: Find more points
    qualityLevel=0.2,     # <-- DECREASED: Accept "less perfect" corners
    minDistance=20,       # <-- DECREASED: Allow points to be closer
    blockSize=7
)
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)
)

# Output / persistence (Still hardcoded, but could be moved)
CSV_FILE_PATH = r"webcam_tamper_log.csv"
VIDEO_SAVE_DIR = r"temper_videos"
VIDEO_FPS = 15.0

# Reader thread (Still hardcoded)
FRAME_QUEUE_MAXSIZE = 1
# -----------------------------
# GLOBAL STATE VARIABLES (internal runtime state)
# -----------------------------
# Many parts of the algorithm use a small set of runtime state variables.
# These are also kept as module-level globals but are accessed/updated through functions.
reference_img = None        # grayscale reference image used for optical flow comparisons
p0_ref = None               # Nx1x2 array of points found in reference image by goodFeaturesToTrack
MOVED_POINTS_FOR_TAMPER = 5  # number of moved points that constitute tampering (set by set_reference)
first_ref_timer = time.time()    # time when program started; used to delay initial reference setting
last_ref_update_time = None  # time when we last refreshed the reference image
# Variables used to handle "persistent" optical-flow tampering -> adaptation to new scene
optical_flow_tamper_active = False      # is adaptation timer running?
optical_flow_tamper_start_time = None   # timestamp when persistent movement started

# -----------------------------
# SETUP: logging, directories, device
# -----------------------------
os.makedirs(VIDEO_SAVE_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

device = "cuda" if torch.cuda.is_available() else "cpu"
logging.info(f"Using device: {device}")
print(f"Using device: {device}")


def start_ffmpeg_writer(output_path, width, height, fps):
    command = [
        'ffmpeg',
        '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-s', f'{width}x{height}',
        '-r', str(fps),
        '-i', '-',
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        output_path
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


# -----------------------------
# MODEL LOADER & PREPROCESS
# -----------------------------
def load_model(model_path: str, num_classes: int = 2):
    """
    Load the ResNet18 model and its weights. Returns (model, transform, labels)
    Exits the program if model file is not found or loading fails.
    """
    logging.info("Loading AI model...")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    try:
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
    except FileNotFoundError:
        logging.error(f"Model file not found at {model_path}. Please check the path.")
        raise
    except Exception as e:
        logging.exception(f"Failed to load model: {e}")
        raise

    model.to(device)
    model.eval()
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    labels = ["Normal", "Tampered"]
    logging.info("Model loaded successfully.")
    return model, transform, labels

# -----------------------------
# CSV Logging Helper
# -----------------------------
def init_csv(csv_path: str):
    """Create CSV header if file does not exist."""
    file_exists = os.path.isfile(csv_path)
    header = ["Start Date", "Start Time", "End Date", "End Time", "Reason", "Camera ID", "Video Path", "Analytics Name"]
    if not file_exists:
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
        logging.info(f"CSV log initialized at {csv_path}")

def log_tamper_event(start_time: datetime, end_time: datetime, reason: str, camera_id: str, video_path: str, analytics_name: str):
    """Append a tamper event to the CSV."""
    with open(CSV_FILE_PATH, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            start_time.strftime("%Y-%m-%d"), start_time.strftime("%H:%M:%S"),
            end_time.strftime("%Y-%m-%d"), end_time.strftime("%H:%M:%S"),
            reason, camera_id, video_path, analytics_name
        ])
    logging.info(f"Tamper event logged: {camera_id} {start_time} -> {end_time} ({reason})")

# -----------------------------
# OPTICAL FLOW / MOTION DETECTION
# -----------------------------

# --- MODIFICATION: This function is updated to use the IGNORE_REGIONS mask ---
def set_reference(gray_frame: np.ndarray):
    """
    Set a new optical flow reference frame.
    Updates global reference_img, p0_ref, MOVED_POINTS_FOR_TAMPER and last_ref_update_time.
    """
    global reference_img, p0_ref, last_ref_update_time, MOVED_POINTS_FOR_TAMPER, move_percent_threshold
    global IGNORE_REGIONS, FRAME_HEIGHT, FRAME_WIDTH  # Added globals
    
    reference_img = gray_frame.copy()

    # --- Create a mask to ignore text regions ---
    # Start with a mask that allows the whole frame (all 255s)
    feature_mask = np.full((FRAME_HEIGHT, FRAME_WIDTH), 255, dtype=np.uint8)
    
    # "Black out" the regions we want to ignore
    for (x1, y1, x2, y2) in IGNORE_REGIONS:
        # Ensure coordinates are valid
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(FRAME_WIDTH, x2), min(FRAME_HEIGHT, y2)
        
        feature_mask[y1:y2, x1:x2] = 0 # Set ignored area to 0
    # --- End of masking logic ---

    # Use the mask in goodFeaturesToTrack
    p0_ref = cv2.goodFeaturesToTrack(reference_img, mask=feature_mask, **FEATURE_PARAMS)

    if p0_ref is not None:
        MOVED_POINTS_FOR_TAMPER = int(len(p0_ref) * move_percent_threshold)
        logging.info(f"Found {len(p0_ref)} features. Tampering threshold set to {MOVED_POINTS_FOR_TAMPER} moved points.")
    else:
        MOVED_POINTS_FOR_TAMPER = 5
        logging.warning("Could not find features to track in reference frame. Using default MOVED_POINTS_FOR_TAMPER=5")
    
    last_ref_update_time = time.time()
    logging.info(f"Reference updated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def detect_motion_with_optical_flow(gray_frame: np.ndarray) -> Tuple[int, int, Optional[np.ndarray]]:
    """
    Calculate optical flow between global reference_img/p0_ref and the passed gray_frame.
    Returns (moved_points_count, total_tracked_points, p1_tracked)
    """
    global reference_img, p0_ref
    if reference_img is None or p0_ref is None:
        return 0, 0, None

    p1_tracked, st, err = cv2.calcOpticalFlowPyrLK(reference_img, gray_frame, p0_ref, None, **LK_PARAMS)
    moved_points_count = 0
    total_tracked = 0

    if p1_tracked is not None and st is not None:
        good_new = p1_tracked[st.flatten() == 1]
        good_old = p0_ref[st.flatten() == 1]
        total_tracked = len(good_new)
        for new, old in zip(good_new, good_old):
            a, b = new.ravel()
            c, d = old.ravel()
            dist = np.sqrt((a - c) ** 2 + (b - d) ** 2)
            if dist > POINT_MOVE_THRESHOLD:
                moved_points_count += 1

    return moved_points_count, total_tracked, p1_tracked

# -----------------------------
# FRAME READER THREAD
# -----------------------------
def video_reader_thread(cap: cv2.VideoCapture, frame_queue: queue.Queue, stop_event: threading.Event):
    """
    Continuously read frames from cap and put the latest into frame_queue.
    If reading fails, attempts to reconnect after a short sleep.
    """
    logging.info("Video reader thread started.")
    while not stop_event.is_set():
        try:
            ret, frame = cap.read()
            if not ret or frame is None:
                logging.warning("Reader thread: Failed to grab frame, attempting to reconnect...")
                try:
                    cap.release()
                except Exception:
                    pass
                # Try to re-open stream after short wait
                time.sleep(5)
                try:
                    new_cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
                    if new_cap.isOpened():
                        cap = new_cap
                        logging.info("Reconnected to video source.")
                    else:
                        logging.warning("Reconnect failed; will retry.")
                        continue
                except Exception as e:
                    logging.exception(f"Exception while reconnecting: {e}")
                    time.sleep(5)
                    continue
            # Put latest frame, drop oldest if queue full
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
            frame_queue.put(frame)
        except Exception as e:
            logging.exception(f"Exception in reader thread: {e}")
            time.sleep(0.5)
    logging.info("Video reader thread stopping.")

def start_frame_reader(video_path: str) -> Tuple[cv2.VideoCapture, queue.Queue, threading.Event, threading.Thread]:
    """
    Create VideoCapture, frame queue, stop_event and start reader thread.
    Returns cap, frame_queue, stop_event, reader_thread
    """
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("Could not open video stream.")
    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)
    stop_event = threading.Event()
    reader_thread = threading.Thread(target=video_reader_thread, args=(cap, frame_queue, stop_event), daemon=True)
    reader_thread.start()
    logging.info("Reader thread launched.")
    return cap, frame_queue, stop_event, reader_thread

# -----------------------------
# AI INFERENCE
# -----------------------------
# def ai_predict(frame_bgr: np.ndarray, model, transform, labels) -> str:
#     """
#     Run model inference on a BGR frame. Returns label string.
#     """
#     img_tensor = transform(frame_bgr).unsqueeze(0).to(device)
#     with torch.no_grad():
#         outputs = model(img_tensor)
#         _, pred = torch.max(outputs, 1)
#         return labels[pred.item()]

def ai_predict(frame_bgr: np.ndarray, model, transform, labels, threshold=0.95) -> str:
    """
    Run model inference with a specific confidence threshold.
    """
    img_tensor = transform(frame_bgr).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        # Convert raw output (logits) to probabilities (0.0 to 1.0)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # Get the highest probability and its index
        conf, pred = torch.max(probabilities, 1)
        conf_value = conf.item()
        label = labels[pred.item()]

        # Only return 'Tampered' if the model is sure enough
        if label == "Tampered" and conf_value >= threshold:
            logging.info(f"AI Tamper Detected! Confidence: {conf_value:.2f}")
            return "Tampered"
        
        return "Normal"

# -----------------------------
# TAMPER EVENT HANDLER (recording + logging)
# -----------------------------
class TamperEventHandler:
    """
    Manages starting/stopping recordings and writing CSV logs.
    Usage:
        handler = TamperEventHandler(...)
        handler.start(reason)
        handler.write_frame(frame)
        handler.stop()
    """
    def __init__(self, camera_id: str, save_dir: str, fps: float, analytics_name: str):
        self.camera_id = camera_id
        self.save_dir = save_dir
        self.fps = fps
        self.analytics_name = analytics_name

        self.active = False
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.start_time: Optional[datetime] = None
        self.video_path: Optional[str] = None
        self.reason: str = ""
        self.kafka_sender = KafkaEventSender()

    def start(self, reason: str = ""):
        if self.active:
            return

        self.start_time = datetime.now()
        self.reason = reason or "Tamper"
        ts = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.filename = f"temp_{ts}.mp4"
        self.video_path = os.path.join(self.save_dir, self.filename)

        self.video_writer = start_ffmpeg_writer(self.video_path, FRAME_WIDTH, FRAME_HEIGHT, VIDEO_FPS)


        self.active = True
        logging.info(f"RECORDING STARTED: {self.video_path}")
        
        # # SEND EVENT TO KAFKA AT START 
        # try:
        #     self.kafka_sender.send_tamper_event(
        #         camera_id=self.camera_id,
        #         clip_path=self.video_path,
        #         reason=self.reason
        #     )
        #     logging.info("📤 Tamper event sent at START.")
        # except Exception as e:
        #     logging.error(f"Failed to send tamper event at START: {e}")



    def write_frame(self, frame_rgb_or_bgr: np.ndarray):
        """Write a frame to the currently active video writer (if any)."""
        if not self.active or self.video_writer is None:
            return
        # Assume frame is BGR as per OpenCV
        try:
            self.video_writer.stdin.write(frame_rgb_or_bgr.tobytes())

        except Exception as e:
            logging.exception(f"Failed writing frame to video: {e}")

    def stop(self):
        """Stop recording, write CSV log, and release writer."""
        if not self.active:
            return
        end_time = datetime.now()
        # Write CSV log entry
        try:
            log_tamper_event(self.start_time, end_time, self.reason, self.camera_id, self.video_path, self.analytics_name)
        except Exception:
            logging.exception("Failed to write CSV log for tamper event.")
        # Release writer
        try:
            if self.video_writer:
                self.video_writer.stdin.close()
                self.video_writer.wait()

        except Exception:
            logging.exception("Failed to release VideoWriter.")
        logging.info(f"RECORDING STOPPED: {self.video_path}")

                # ---- SEND EVENT TO KAFKA ----
        try:
            self.kafka_sender.send_tamper_event(
                camera_id=self.camera_id,
                clip_path=self.video_path,
                reason=self.reason,
                filename=self.filename
            )
        except Exception as e:
            logging.error(f"Failed to send tamper event to Kafka: {e}")
        # Reset state
        self.active = False
        self.video_writer = None
        self.start_time = None
        self.video_path = None
        self.reason = ""
# -----------------------------
# KAFKA EVENT SENDER
# -----------------------------

class KafkaEventSender:
    def __init__(self):
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKERS,
                value_serializer=lambda v: json.dumps(v).encode("utf-8")
            )
            logging.info(f"Kafka producer connected to {KAFKA_BROKERS}")
        except NoBrokersAvailable:
            logging.error("Kafka broker not available!")
            self.producer = None

    def send_tamper_event(self, camera_id, clip_path, reason,filename):
        if self.producer is None:
            return

        confidence_score = 0.0
        description = ""

        if reason == "AI":
            confidence_score = 0.95
            description = "Camera tamper detected by AI model."
        elif reason == "OpticalFlow":
            confidence_score = 0.80
            description = "Camera tamper detected by optical flow."
        else:
            confidence_score = 0.5
            description = f"Camera tamper detected ({reason})."

        event = {
            "event_id": str(uuid.uuid4()),
            "customer_id": CUSTOMER_ID,
            "camera_id": camera_id,
            "edge_server_id": EDGE_SERVER_ID,
           "event_type": "camera_tampering",
           "ai_model_name": "camera_tampering",

            "priority": "CRITICAL",
            "timestamp":  datetime.utcnow().replace(microsecond=0).isoformat() + "Z",

            "confidence": confidence_score,
            "clip_path": clip_path,  
            "clip_url": filename,   
            "description": description,
            "event_metadata": {
                "site_name": SITE_NAME,
                "reason": "test",}
        }

        topic = f"{KAFKA_TOPIC_PREFIX}.events.critical"

        try:
            self.producer.send(topic, event)
            self.producer.flush()
            logging.info("📤 Tamper event sent to Kafka.")
        except Exception as e:
            logging.error(f"Failed to send Kafka event: {e}")




# -----------------------------
# MAIN PROCESSING LOOP (combines AI + optical flow & controls event lifecycle)
# -----------------------------
def run_camera_tampering():
    """
    Main entry point. Loads model, starts reader thread, and runs the main processing loop.
    """
    global reference_img, p0_ref, first_ref_timer, last_ref_update_time
    global optical_flow_tamper_active, optical_flow_tamper_start_time
    current_tamper_start_time = None
    # Init CSV and model
    init_csv(CSV_FILE_PATH)
    try:
        model, transform, labels = load_model(MODEL_PATH)
    except Exception as e:
        logging.error("Exiting due to model load error.")
        return

    # Start video reader
    try:
        cap, frame_queue, stop_event, reader_thread = start_frame_reader(VIDEO_PATH)
    except Exception as e:
        logging.error(f"Could not start frame reader: {e}")
        return

    handler = TamperEventHandler(CAMERA_ID, VIDEO_SAVE_DIR, VIDEO_FPS, ANALYTICS_NAME)

    logging.info("Starting main processing loop...")
    try:
        while True:
            try:
                frame = frame_queue.get_nowait()
            except queue.Empty:
                # normal when reader is slower; wait a little and continue
                time.sleep(0.01)
                continue

            # Resize to processing size (keeps consistent video output size)
            try:
                frame_resize = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            except Exception as e:
                logging.exception(f"Failed to resize frame: {e}")
                continue

            # final_label = "Normal"
            # tamper_reason = ""
            current_time = time.time()
            raw_detection = False
            raw_reason = ""

            # 1) AI model inference (always run)
            try:
                model_prediction = ai_predict(frame_resize, model, transform, labels, threshold=0.95)
            except Exception as e:
                logging.exception(f"AI inference failed: {e}")
                model_prediction = "Normal"

            if model_prediction == "Tampered":
                raw_detection = True
                raw_reason = "AI"
            elif ENABLE_MOTION_DETECTION:
                # optical flow path
                gray_frame = cv2.cvtColor(frame_resize, cv2.COLOR_BGR2GRAY)

                # If no reference exists, wait WAIT_TIME then set initial reference
                if reference_img is None:
                    elapsed = current_time - first_ref_timer
                    # show remaining time on frame (optional)
                    cv2.putText(frame_resize, f"Setting reference in {max(0, int(WAIT_TIME - elapsed))}s",
                                (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                    if elapsed >= WAIT_TIME:
                        set_reference(gray_frame)
                else:
                    # Periodic refresh
                    if last_ref_update_time is None or (current_time - last_ref_update_time) > REF_UPDATE_INTERVAL:
                        logging.info("Periodic reference refresh triggered.")
                        set_reference(gray_frame)
                        # Continue to next loop to let new reference settle
                        continue

                    # If points lost, try to set a new reference
                    if p0_ref is None or len(p0_ref) == 0:
                        logging.warning("No feature points found; resetting reference.")
                        set_reference(gray_frame)
                        continue

                    # Optical flow calc
                    moved_points_count, total_tracked, p1_tracked = detect_motion_with_optical_flow(gray_frame)

                    # Draw features if enabled
                    if p1_tracked is not None and SHOW_MOTION_FEATURES and total_tracked > 0:
                        st = None
                        try:
                            # Recompute st mask by matching size
                            # Using mask from calcOpticalFlow is internal; for display we derive moved status per point.
                            p1 = p1_tracked.reshape(-1, 2)
                            p0 = p0_ref.reshape(-1, 2)[:len(p1)]
                            for (a, b), (c, d) in zip(p1, p0):
                                dist = np.sqrt((a - c) ** 2 + (b - d) ** 2)
                                is_moved = dist > POINT_MOVE_THRESHOLD
                                color = (0, 0, 255) if is_moved else (0, 255, 0)
                                cv2.line(frame_resize, (int(a), int(b)), (int(c), int(d)), color, 2)
                                cv2.circle(frame_resize, (int(a), int(b)), 5, color, -1)
                        except Exception:
                            # If anything fails while drawing, ignore drawing
                            pass

                    # Check tamper condition
                    if moved_points_count >= MOVED_POINTS_FOR_TAMPER:
                        raw_detection = True
                        raw_reason = "OpticalFlow"
                        # Adaptation logic for persistent motion: if movement lasts > WAIT_TIME, become new reference
                        if not optical_flow_tamper_active:
                            optical_flow_tamper_active = True
                            optical_flow_tamper_start_time = current_time
                            logging.debug("Optical flow tamper timer started.")
                        elif (current_time - optical_flow_tamper_start_time) > WAIT_TIME:
                            logging.info(f"Persistent motion for >{WAIT_TIME}s detected; adapting to new scene.")
                            set_reference(gray_frame)
                            optical_flow_tamper_active = False
                            # final_label = "Normal"  # we adapt to new scene - do not flag as tamper after adaptation
                    else:
                        # stable scene - reset adaptation timer
                        optical_flow_tamper_active = False

            final_label = "Normal" # Default
            tamper_reason = ""

            if raw_detection:
                if current_tamper_start_time is None:
                    # First frame of detection, start timer
                    current_tamper_start_time = time.time()
                elif (time.time() - current_tamper_start_time) >= TAMPER_CONFIRMATION_DELAY:
                    # Timer exceeded threshold -> CONFIRM EVENT
                    final_label = "Tampered"
                    tamper_reason = raw_reason
                    # Optional: Print countdown or debug info
                    # print(f"Tamper Confirmed! Duration: {time.time() - current_tamper_start_time:.1f}s")
            else:
                # No detection in this frame, reset timer
                current_tamper_start_time = None


            # STATE MACHINE: Recording & Logging
            is_tampering_now = (final_label == "Tampered")
            # START recording if tamper and not currently recording
            if is_tampering_now and not handler.active:
                handler.start(reason=tamper_reason)
            # STOP recording if not tampering and currently recording
            elif (not is_tampering_now) and handler.active:
                handler.stop()

            # If recording, write frame
            if handler.active:
                handler.write_frame(frame_resize)

            # Display overlay
            color = (0, 0, 255) if is_tampering_now else (0, 255, 0)
            display_text = f"Status: {final_label}"
            cv2.putText(frame_resize, display_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            if handler.active:
                cv2.putText(frame_resize, "RECORDING", (FRAME_WIDTH - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Camera Tampering Detection", frame_resize)

            # allow 'q' to quit (non-blocking)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logging.info("'q' pressed, exiting main loop.")
                break

    except KeyboardInterrupt:
        logging.info("KeyboardInterrupt received, stopping.")
    except Exception:
        logging.exception("Unhandled exception in main loop.")
    finally:
        # Cleanup sequence
        logging.info("Cleaning up resources...")
        try:
            stop_event.set()
        except Exception:
            pass

        try:
            if reader_thread.is_alive():
                reader_thread.join(timeout=2.0)
        except Exception:
            pass

        # If recording, finalize
        try:
            if handler.active:
                logging.info("Stopping active recording before exit.")
                handler.stop()
        except Exception:
            logging.exception("Error while stopping handler during cleanup.")

        try:
            cap.release()
        except Exception:
            pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        logging.info(f"Stream closed. Logs are in {CSV_FILE_PATH}, videos are in {VIDEO_SAVE_DIR}")

# -----------------------------
# ENTRYPOINT
# -----------------------------
if __name__ == "__main__":
    run_camera_tampering()