import os
import cv2
import csv
import time
from collections import deque
import threading
import queue
import asyncio
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from typing import List, Dict, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
import json
from pathlib import Path
import logging

# Face recognition imports
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch
import torch.nn.functional as F
from PIL import Image
import pickle
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.metrics.pairwise import cosine_similarity
import math
import requests

# MySQL import
import pymysql
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)

# ---------- OPTIMIZED CONFIG ----------
CONFIDENCE_THRESHOLD = 0.6
VIOLATION_TIME_SEC = 0.2
RTSP_URL = "rtsp://admin:S%40nj0yM%40nn%40789@192.168.30.196:554"

# Non-compliance zone (focus area)
LINE_Y_MIN = 200
LINE_Y_MAX = 550
ZONE_MARGIN = 3  # Pixels to expand zone for detection
FACE_CLASS_IDS = [0]  # Adjust if your face model uses a different index

face_positions = {}  # Store last center_y for each face ID
entry_count = 0

# Optimized processing parameters
STREAM_WIDTH = 960  # Increased resolution for better detection
STREAM_HEIGHT = 620
DETECTION_WIDTH = 960  # Detection happens at lower resolution
DETECTION_HEIGHT = 620
FRAME_SKIP = 1  # Reduced for smoother video
PROCESSING_FPS = 20  # Detection FPS (independent of streaming FPS)

# Threading and queue optimization
MAX_QUEUE_SIZE = 3
STREAM_FPS = 20  # Target streaming FPS

FPS = 30  # Adjust if different
PRE_SECONDS = 3
POST_SECONDS = 3

frame_buffer = deque(maxlen=FPS * PRE_SECONDS)  # store last PRE_SECONDS of frames
saving_video = False
save_until_time = 0
post_frames = []

# Video buffer configuration
VIDEO_BUFFER_SECONDS = 3  # seconds to store before violation
VIDEO_POST_SECONDS = 2    # seconds to store after violation
VIDEO_BUFFER_FPS = 20     # FPS for video recording
MAX_BUFFER_FRAMES = VIDEO_BUFFER_SECONDS * VIDEO_BUFFER_FPS

# Global video buffer
video_frame_buffer = []
video_buffer_lock = threading.Lock()

# ---------- FACE RECOGNITION CONFIG ----------
KNOWN_FACES_DIR = Path("known_faces")
KNOWN_FACES_DIR.mkdir(exist_ok=True)

FACE_EMBEDDINGS_FILE = "face_embeddings.pkl"
FACE_VISIBILITY_THRESHOLD = 0.8  # 70% minimum visibility for violation
FACE_RECOGNITION_THRESHOLD = 0.6  # Lower = stricter matching
FACE_DETECTION_CONFIDENCE = 0.95

# Face recognition models will be initialized in the detector class
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Face recognition device: {device}")

# Face alignment and processing constants
FACE_INPUT_SIZE = 112  # Standard FaceNet input size
FACE_ALIGN_SIZE = 160  # MTCNN output size before resizing to 112x112
EYE_ALIGNMENT_THRESHOLD = 5.0  # Minimum eye distance for alignment

# Database configuration from .env
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': int(os.getenv('DB_PORT', 3306)),
    'user': os.getenv('DB_USER'),
    'password': os.getenv('DB_PASSWORD'),
    'database': os.getenv('DB_NAME'),
    'charset': 'utf8mb4'
}

# Hooter/Alarm configuration
HOOTER_ENABLED = True
HOOTER_IP = "192.168.30.21"
HOOTER_RELAY = 4
HOOTER_ON_URL = f"http://{HOOTER_IP}/80/07"
HOOTER_OFF_URL = f"http://{HOOTER_IP}/80/06"
HOOTER_TIMEOUT = 5.0  # Seconds before auto-off if request fails
HOOTER_DURATION = 10  # Hooter will sound for 10 seconds

# ---------- PYDANTIC MODELS ----------
class ViolationRecord(BaseModel):
    timestamp: str
    confidence: float
    image_path: str
    center_y: int

class SystemStatus(BaseModel):
    status: str
    violations_count: int
    current_frame: Optional[str] = None
    last_violation: Optional[ViolationRecord] = None

class DetectionResult(BaseModel):
    frame_base64: str
    violations: List[Dict]
    timestamp: str
    zone_active: bool

# ---------- FASTAPI SETUP ----------
app = FastAPI(title="Hairnet Detection System", version="3.0.0")

# Create necessary directories
report_time = datetime.now().strftime("%Y%m%d%H%M%S")
OUTPUT_DIR = Path("C:/Users/animeshmanna/Desktop/Hairnet-Detection/violations") / f"report_QA_Room_{report_time}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIOLATION_FACES_DIR = OUTPUT_DIR / "violation_faces"
VIOLATION_FACES_DIR.mkdir(exist_ok=True)

VIOLATION_VIDEO_DIR = OUTPUT_DIR / "violation_videos"
VIOLATION_VIDEO_DIR.mkdir(exist_ok=True)

STATIC_DIR = Path("static")
STATIC_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------- GLOBAL VARIABLES ----------
hairnet_model = None
cap = None
detection_active = False
violations_log = []
current_frame = None
current_violations = []
websocket_connections = set()

# Optimized processing queues
detection_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
display_frame = None
display_frame_lock = threading.Lock()

# ---------- NEW: thread control and reader ref ----------
stop_event = threading.Event()   # when set -> stop threads/loops
reader_thread: Optional[threading.Thread] = None

# ---------- OPTIMIZED DETECTOR CLASS ----------
class OptimizedHairnetDetector:
    def __init__(self):
        self.hairnet_model = YOLO("runs/detect/train/weights/best.pt")
        self.face_model = YOLO("yolov8m-face.pt")
        self.hairnet_class_names = self.hairnet_model.names
        
        # Face tracking for entry counting (DISABLED as requested)
        self.face_tracks = {}
        self.entry_count = 0
        self.max_missed_frames = 30
        self.track_faces_enabled = False  # DISABLED - no entry face saving
        
        # Face recognition setup
        self.setup_face_recognition()
        self.setup_face_recognition = setup_face_recognition.__get__(self)
        self.load_known_faces_with_alignment = load_known_faces_with_alignment.__get__(self)
        self.recognize_face_with_alignment = recognize_face_with_alignment.__get__(self)
        
        # Violation recording setup
        self.recording_violation_video = False
        self.violation_video_writer = None
        self.violation_video_path = None
        self.violation_start_time = None
        self.frames_recorded_post_violation = 0
        self.video_codec = cv2.VideoWriter_fourcc(*'mp4v')
        
        # Violation tracking
        self.no_hairnet_start_time = None
        self.violation_active = False
        self.last_alarm_time = 0
        self.violation_count = 0
        self.violation_face_save_count = 0
        
        # Performance optimization
        self.last_detection_time = 0
        self.detection_interval = 1.0 / PROCESSING_FPS
        
        # Zone optimization - pre-calculate zone boundaries
        self.zone_y_min = max(0, LINE_Y_MIN - ZONE_MARGIN)
        self.zone_y_max = min(DETECTION_HEIGHT, LINE_Y_MAX + ZONE_MARGIN)

        # Track saved faces per violation to prevent duplicates
        self.current_violation_saved_faces = set()  # Store employee_ids saved in current violation
        
        # Face visibility detection parameters
        self.min_face_visibility = FACE_VISIBILITY_THRESHOLD  # 70% minimum visibility for violations
        self.face_area_threshold = 400   # Minimum face area in pixels (20x20)
        
        # Violation faces directory (no entry faces)
        self.violation_faces_dir = OUTPUT_DIR / "violation_faces"
        self.violation_faces_dir.mkdir(exist_ok=True)

        # Hooter state tracking
        self.hooter_active = False
        self.hooter_last_triggered = 0
        self.hooter_auto_off_timer = None
        
        # Log file setup with employee info - MODIFIED CSV HEADERS
        self.log_file = OUTPUT_DIR / "violation_log.csv"
        with open(self.log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Timestamp', 'Employee_ID', 'Employee_Name', 'Confidence', 
                           'Face_Confidence', 'Violation_Image', 'Violation_Faces', 'Violation_Video', 'Original_Known_Faces'])
    
    def setup_face_recognition(self):
        """Initialize enhanced face recognition with alignment and FaceNet"""
        try:
            print("🔍 Initializing enhanced face recognition with alignment...")
            
            # Initialize MTCNN for face detection, landmark detection, and cropping
            self.mtcnn = MTCNN(
                image_size=FACE_ALIGN_SIZE,  # 160x160 for initial processing
                margin=20,  # Margin around detected face
                min_face_size=40,  # Minimum face size to detect
                thresholds=[0.6, 0.7, 0.7],  # P-Net, R-Net, O-Net thresholds
                factor=0.709, 
                post_process=False,  # We'll do our own preprocessing
                device=device,
                keep_all=False,  # Only keep the best face detection
                select_largest=True  # Select the largest face if multiple detected
            )
            
            # Initialize InceptionResnetV1 (FaceNet) for face embeddings
            self.resnet = InceptionResnetV1(
                pretrained='vggface2',  # Pre-trained on VGGFace2 dataset
                classify=False,  # Use as feature extractor, not classifier
                device=device
            ).eval()
            
            # Load or create face embeddings database with alignment
            self.load_known_faces_with_alignment()
            
            print(f"✅ Enhanced face recognition initialized with {len(self.known_embeddings)} known faces")
            print("🎯 Features: Face alignment, 112x112 normalization, FaceNet embeddings, Cosine similarity")
            
        except Exception as e:
            print(f"❌ Enhanced face recognition initialization failed: {e}")
            self.mtcnn = None
            self.resnet = None
            self.known_embeddings = {}
            self.known_names = {}

    
    def load_known_faces_with_alignment(self):
        """Load known face embeddings with face alignment and consistent preprocessing"""
        self.known_embeddings = {}
        self.known_names = {}
        
        embeddings_file = KNOWN_FACES_DIR / f"aligned_face_embeddings_{FACE_INPUT_SIZE}.pkl"
        cached_data = {}
        
        # Try to load cached embeddings
        if embeddings_file.exists():
            try:
                with open(embeddings_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    print(f"📁 Found cached aligned embeddings: {len(cached_data.get('embeddings', {}))}")
            except Exception as e:
                print(f"⚠️ Failed to load cached aligned embeddings: {e}")
                cached_data = {}
        
        # Always scan folders for new/updated faces
        print("🔄 Scanning faces with alignment and FaceNet processing...")
        
        current_folders = set()
        current_images = {}
        needs_update = False
        
        # Scan all person folders
        for person_folder in KNOWN_FACES_DIR.iterdir():
            if not person_folder.is_dir():
                continue
                
            folder_name = person_folder.name
            current_folders.add(folder_name)
            
            # Get all image files
            image_files = set()
            for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
                image_files.update([f.name for f in person_folder.glob(ext)])
            
            current_images[folder_name] = image_files
        
        # Check for changes (same logic as before)
        cached_folders = set(cached_data.get('folder_structure', {}).keys()) if cached_data else set()
        cached_images = cached_data.get('folder_structure', {}) if cached_data else {}
        
        # Check for new/updated folders
        new_folders = current_folders - cached_folders
        if new_folders or not cached_data:
            needs_update = True
        
        for folder in current_folders.intersection(cached_folders):
            if current_images[folder] != set(cached_images.get(folder, [])):
                needs_update = True
                break
        
        # Load cached or process folders
        if not needs_update and cached_data:
            self.known_embeddings = cached_data.get('embeddings', {})
            self.known_names = cached_data.get('names', {})
            print(f"✅ Using cached aligned embeddings - no changes detected")
            return
        
        print(f"🔄 Processing faces with alignment (changes detected)...")
        
        # Start with cached embeddings for unchanged folders
        if cached_data:
            self.known_embeddings = cached_data.get('embeddings', {})
            self.known_names = cached_data.get('names', {})
        
        # Process new/changed folders
        folders_to_process = list(new_folders) if cached_data else list(current_folders)
        
        if cached_data:
            for folder in current_folders.intersection(cached_folders):
                if current_images[folder] != set(cached_images.get(folder, [])):
                    folders_to_process.append(folder)
        
        # Process folders with alignment
        for folder_name in folders_to_process:
            person_folder = KNOWN_FACES_DIR / folder_name
            if not person_folder.exists():
                continue
                
            print(f"🎯 Processing with alignment: {folder_name}")
            
            # Parse folder name
            try:
                parts = folder_name.split('_', 1)
                if len(parts) == 2:
                    employee_id = parts[0]
                    employee_name = parts[1].replace('_', ' ')
                else:
                    employee_id = folder_name
                    employee_name = folder_name
            except:
                employee_id = folder_name
                employee_name = folder_name
            
            # Process images with alignment
            person_embeddings = []
            image_files = []
            for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
                image_files.extend(list(person_folder.glob(ext)))
            
            successful_alignments = 0
            for img_path in image_files:
                try:
                    # Load image
                    img = Image.open(img_path).convert('RGB')
                    
                    # Detect face and landmarks with MTCNN
                    boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)
                    
                    if boxes is not None and len(boxes) > 0 and landmarks is not None:
                        # Use the best detection (first one, since select_largest=True)
                        box = boxes[0]
                        landmark = landmarks[0]
                        prob = probs[0]
                        
                        if prob > 0.8:  # High confidence face detection
                            # Extract eye positions from landmarks
                            # MTCNN landmarks: [left_eye, right_eye, nose, mouth_left, mouth_right]
                            left_eye = (landmark[0][0], landmark[0][1])   # Left eye
                            right_eye = (landmark[1][0], landmark[1][1])  # Right eye
                            
                            # Crop face region with margin
                            x1, y1, x2, y2 = box.astype(int)
                            margin = 20
                            face_img = img.crop((
                                max(0, x1-margin), 
                                max(0, y1-margin), 
                                min(img.width, x2+margin), 
                                min(img.height, y2+margin)
                            ))
                            
                            # Adjust eye coordinates for cropped image
                            crop_left_eye = (left_eye[0] - max(0, x1-margin), left_eye[1] - max(0, y1-margin))
                            crop_right_eye = (right_eye[0] - max(0, x1-margin), right_eye[1] - max(0, y1-margin))
                            
                            # Apply face alignment and resize to 112x112
                            aligned_face = align_face_by_eyes(face_img, crop_left_eye, crop_right_eye, FACE_INPUT_SIZE)
                            
                            # Preprocess for FaceNet
                            face_tensor = preprocess_face_for_facenet(aligned_face)
                            
                            if face_tensor is not None:
                                # Generate embedding with FaceNet
                                with torch.no_grad():
                                    embedding = self.resnet(face_tensor).detach().cpu().numpy().flatten()
                                    # L2 normalize embedding (standard for FaceNet)
                                    embedding = embedding / np.linalg.norm(embedding)
                                    person_embeddings.append(embedding)
                                    successful_alignments += 1
                    
                except Exception as e:
                    print(f"⚠️ Error processing with alignment {img_path}: {e}")
                    continue
            
            if person_embeddings:
                # Average embeddings for this person (L2 normalized)
                avg_embedding = np.mean(person_embeddings, axis=0)
                avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)  # Normalize final embedding
                
                self.known_embeddings[employee_id] = avg_embedding
                self.known_names[employee_id] = employee_name
                print(f"✅ Aligned processing: {employee_name} ({employee_id}) - {successful_alignments}/{len(image_files)} faces aligned")
            else:
                print(f"⚠️ No alignable faces found for {folder_name}")
        
        # Update cache
        if self.known_embeddings:
            try:
                cache_data = {
                    'embeddings': self.known_embeddings,
                    'names': self.known_names,
                    'folder_structure': current_images,
                    'last_updated': datetime.now().isoformat(),
                    'alignment_enabled': True,
                    'face_size': FACE_INPUT_SIZE,
                    'model': 'FaceNet_aligned'
                }
                with open(embeddings_file, 'wb') as f:
                    pickle.dump(cache_data, f)
                print(f"💾 Updated aligned embeddings cache with {len(self.known_embeddings)} employees")
            except Exception as e:
                print(f"⚠️ Failed to update aligned cache: {e}")
        
        print(f"✅ Aligned face loading complete: {len(self.known_embeddings)} employees ready")

    def force_reload_all_faces(self):
        """Force reload all faces from scratch - ignore cache"""
        print("🔄 FORCE RELOAD: Processing all known faces from scratch...")
        
        # Clear existing data
        self.known_embeddings = {}
        self.known_names = {}
        
        # Delete cache file to force fresh processing
        embeddings_file = KNOWN_FACES_DIR / FACE_EMBEDDINGS_FILE
        if embeddings_file.exists():
            try:
                embeddings_file.unlink()
                print("🗑️ Deleted old cache file")
            except Exception as e:
                print(f"⚠️ Could not delete cache file: {e}")
        
        # Process all folders from scratch
        for person_folder in KNOWN_FACES_DIR.iterdir():
            if not person_folder.is_dir():
                continue
                
            folder_name = person_folder.name
            print(f"🔄 Processing folder: {folder_name}")
            
            # Parse folder name: AA001_Animesh Manna
            try:
                parts = folder_name.split('_', 1)
                if len(parts) == 2:
                    employee_id = parts[0]
                    employee_name = parts[1].replace('_', ' ')
                else:
                    employee_id = folder_name
                    employee_name = folder_name
            except:
                employee_id = folder_name
                employee_name = folder_name
            
            # Process all images in the folder
            person_embeddings = []
            image_files = []
            for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
                image_files.extend(list(person_folder.glob(ext)))
            
            processed_count = 0
            for img_path in image_files:
                try:
                    # Load and process image
                    img = Image.open(img_path).convert('RGB')
                    
                    # Extract face using MTCNN
                    img_cropped = self.mtcnn(img)
                    
                    if img_cropped is not None:
                        # Get face embedding
                        img_cropped = img_cropped.unsqueeze(0).to(device)
                        embedding = self.resnet(img_cropped).detach().cpu().numpy().flatten()
                        person_embeddings.append(embedding)
                        processed_count += 1
                    
                except Exception as e:
                    print(f"⚠️ Error processing {img_path}: {e}")
                    continue
            
            if person_embeddings:
                # Average embeddings for this person
                avg_embedding = np.mean(person_embeddings, axis=0)
                self.known_embeddings[employee_id] = avg_embedding
                self.known_names[employee_id] = employee_name
                print(f"✅ FORCE RELOAD: {employee_name} ({employee_id}) - {processed_count}/{len(image_files)} images processed")
            else:
                print(f"⚠️ FORCE RELOAD: No valid faces in {folder_name}")
        
        # Create new cache
        if self.known_embeddings:
            try:
                current_images = {}
                for person_folder in KNOWN_FACES_DIR.iterdir():
                    if person_folder.is_dir():
                        image_files = set()
                        for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
                            image_files.update([f.name for f in person_folder.glob(ext)])
                        current_images[person_folder.name] = list(image_files)
                
                cache_data = {
                    'embeddings': self.known_embeddings,
                    'names': self.known_names,
                    'folder_structure': current_images,
                    'last_updated': datetime.now().isoformat()
                }
                with open(embeddings_file, 'wb') as f:
                    pickle.dump(cache_data, f)
                print(f"💾 FORCE RELOAD: Created new cache with {len(self.known_embeddings)} employees")
            except Exception as e:
                print(f"⚠️ FORCE RELOAD: Failed to create cache: {e}")
        
        print(f"✅ FORCE RELOAD COMPLETE: {len(self.known_embeddings)} employees ready for recognition")
    
    def recognize_face_with_alignment(self, face_image):
        """
        Enhanced face recognition with alignment and cosine similarity
        Args:
            face_image: OpenCV image (BGR)
        Returns: 
            (employee_id, employee_name, cosine_similarity_score) or (None, "Unknown", 0.0)
        """
        if self.mtcnn is None or self.resnet is None or not self.known_embeddings:
            return None, "Unknown", 0.0
        
        try:
            # Check basic face quality first
            if not self.is_face_sufficiently_visible(face_image):
                return None, "Unknown", 0.0
            
            # Convert BGR to RGB and create PIL image
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(face_rgb)
            
            # Detect face and landmarks
            boxes, probs, landmarks = self.mtcnn.detect(pil_image, landmarks=True)
            
            if boxes is None or len(boxes) == 0 or landmarks is None:
                return None, "Unknown", 0.0
            
            # Use best detection
            box = boxes[0]
            landmark = landmarks[0]
            prob = probs[0]
            
            if prob < FACE_DETECTION_CONFIDENCE:
                return None, "Unknown", 0.0
            
            # Extract eye positions
            left_eye = (landmark[0][0], landmark[0][1])
            right_eye = (landmark[1][0], landmark[1][1])
            
            # Apply face alignment and resize to 112x112
            aligned_face = align_face_by_eyes(pil_image, left_eye, right_eye, FACE_INPUT_SIZE)
            
            # Preprocess for FaceNet
            face_tensor = preprocess_face_for_facenet(aligned_face)
            
            if face_tensor is None:
                return None, "Unknown", 0.0
            
            # Generate embedding
            with torch.no_grad():
                embedding = self.resnet(face_tensor).detach().cpu().numpy().flatten()
                # L2 normalize
                embedding = embedding / np.linalg.norm(embedding)
            
            # Find best match using cosine similarity
            best_match_id = None
            best_match_name = "Unknown"
            best_similarity = 0.0
            
            for employee_id, known_embedding in self.known_embeddings.items():
                similarity = calculate_cosine_similarity(embedding, known_embedding)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = employee_id
                    best_match_name = self.known_names.get(employee_id, employee_id)
            
            # Check if match is good enough (cosine similarity threshold)
            cosine_threshold = 0.6  # Adjusted threshold for cosine similarity
            if best_similarity >= cosine_threshold:
                return best_match_id, best_match_name, best_similarity
            else:
                return None, "Unknown", best_similarity
                
        except Exception as e:
            print(f"⚠️ Enhanced face recognition error: {e}")
            return None, "Unknown", 0.0
        
    def is_face_sufficiently_visible(self, face_image, visibility_threshold=0.7):
        """
        Check if face is sufficiently visible (>70%) and has good quality
        Returns: True if face is good enough for recognition, False otherwise
        """
        try:
            height, width = face_image.shape[:2]
            face_area = height * width
            
            # Check minimum face area
            if face_area < self.face_area_threshold:
                return False
            
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            
            # Check for sufficient contrast/detail using standard deviation
            std_dev = np.std(gray)
            if std_dev < 15:  # Too uniform/blurry
                return False
            
            # Use face detection to estimate visibility
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(face_rgb)
            
            # Try to detect face with MTCNN
            try:
                boxes, probs = self.mtcnn.detect(pil_image)
                if boxes is None or len(boxes) == 0:
                    return False
                
                # Check if detected face covers sufficient area of the image
                box = boxes[0]  # Take first/best detection
                face_box_area = (box[2] - box[0]) * (box[3] - box[1])
                visibility_ratio = face_box_area / (width * height)
                
                # Face should cover at least 70% of the given face image for violation
                if visibility_ratio < visibility_threshold:
                    return False
                    
                # Check detection confidence
                if probs[0] < FACE_DETECTION_CONFIDENCE:
                    return False
                    
            except Exception:
                # If MTCNN fails, fall back to basic checks
                pass
            
            return True
            
        except Exception as e:
            print(f"⚠️ Face visibility check error: {e}")
            return False

    def is_in_zone(self, center_y, margin=0):
        """Check if detection is within the compliance zone"""
        return (LINE_Y_MIN - margin) <= center_y <= (LINE_Y_MAX + margin)
    
    def crop_to_zone(self, frame):
        """Crop frame to focus on the compliance zone area only"""
        height, width = frame.shape[:2]
        
        # Calculate crop boundaries with some padding (use original zone coordinates)
        crop_y_start = max(0, int((LINE_Y_MIN - ZONE_MARGIN) * height / STREAM_HEIGHT))
        crop_y_end = min(height, int((LINE_Y_MAX + ZONE_MARGIN) * height / STREAM_HEIGHT))
        
        # Ensure we have a valid crop area
        if crop_y_end <= crop_y_start:
            crop_y_start = 0
            crop_y_end = height
        
        # Crop the frame to zone area
        cropped = frame[crop_y_start:crop_y_end, :]
        
        return cropped, crop_y_start
    
    def start_violation_video_recording(self, timestamp):
        """Start recording violation video with buffered frames"""
        global video_frame_buffer
        
        if self.recording_violation_video:
            return None
        
        try:
            self.violation_video_path = VIOLATION_VIDEO_DIR / f"violation_video_{timestamp}.mp4"
            
            # Create video writer
            self.violation_video_writer = cv2.VideoWriter(
                str(self.violation_video_path),
                self.video_codec,
                VIDEO_BUFFER_FPS,
                (STREAM_WIDTH, STREAM_HEIGHT)
            )
            
            if not self.violation_video_writer.isOpened():
                logging.error("Failed to open video writer")
                return None
            
            # Write buffered frames (previous 2 seconds)
            with video_buffer_lock:
                for buffered_frame in video_frame_buffer:
                    self.violation_video_writer.write(buffered_frame)
            
            self.recording_violation_video = True
            self.violation_start_time = time.time()
            self.frames_recorded_post_violation = 0
            
            logging.info(f"Started violation video recording: {self.violation_video_path}")
            return str(self.violation_video_path)
            
        except Exception as e:
            logging.exception(f"Error starting violation video: {e}")
            return None
    
    def write_violation_frame(self, frame):
        """Write frame to violation video if recording"""
        if not self.recording_violation_video or not self.violation_video_writer:
            return
        
        try:
            self.violation_video_writer.write(frame)
            self.frames_recorded_post_violation += 1
            
            # Stop recording after VIDEO_POST_SECONDS
            if self.frames_recorded_post_violation >= (VIDEO_POST_SECONDS * VIDEO_BUFFER_FPS):
                self.stop_violation_video_recording()
                
        except Exception as e:
            logging.exception(f"Error writing violation frame: {e}")
            self.stop_violation_video_recording()
    
    def stop_violation_video_recording(self):
        """Stop violation video recording"""
        if not self.recording_violation_video:
            return
        
        try:
            if self.violation_video_writer:
                self.violation_video_writer.release()
                self.violation_video_writer = None
            
            self.recording_violation_video = False
            duration = time.time() - self.violation_start_time if self.violation_start_time else 0
            
            logging.info(f"Stopped violation video recording. Duration: {duration:.2f}s, Path: {self.violation_video_path}")
            
        except Exception as e:
            logging.exception(f"Error stopping violation video: {e}")
    
    def save_violation_faces(self, frame, face_boxes, violation_timestamp, crop_offset=0):
        """
        Save faces during violations with 70% visibility requirement and duplicate prevention
        Returns: list of face data dicts - ONLY returns successfully saved faces with >70% visibility
        """
        # Reset saved faces tracker for new violation
        self.current_violation_saved_faces.clear()
        
        violation_faces_data = []
        
        for i, box in enumerate(face_boxes):
            x1, y1, x2, y2, conf, cls = box
            if conf < 0.5:
                continue

            # center in detection coordinates (zone_frame coords) and add crop offset
            center_y_det = (y1 + y2) / 2.0 + crop_offset

            # Convert detection -> stream coordinates
            center_y_stream = center_y_det * (STREAM_HEIGHT / DETECTION_HEIGHT)

            # Only save faces that are in the violation zone (stream coords)
            if not self.is_in_zone(center_y_stream):
                continue

            # Crop face from zone_frame (detection coords)
            face_y1 = max(0, int(y1))
            face_y2 = min(frame.shape[0], int(y2))
            face_x1 = max(0, int(x1))
            face_x2 = min(frame.shape[1], int(x2))

            if face_y2 <= face_y1 or face_x2 <= face_x1:
                continue

            face_region = frame[face_y1:face_y2, face_x1:face_x2]
            if face_region.size > 0:
                try:
                    # CRITICAL: Check 70% visibility FIRST before recognition
                    if not self.is_face_sufficiently_visible(face_region, FACE_VISIBILITY_THRESHOLD):
                        logging.info(f"[FACE SKIP] Face visibility <70% - not counting as violation")
                        continue
                    
                    # Perform face recognition ONLY if face is >70% visible
                    employee_id, employee_name, face_confidence = self.recognize_face_with_alignment(face_region)
                    
                    # Skip if this person's face was already saved in current violation
                    if employee_id and employee_id in self.current_violation_saved_faces:
                        logging.info(f"[FACE SKIP] {employee_name} ({employee_id}) already saved in this violation")
                        continue
                    
                    # For unknown faces, check if it's too similar to already saved unknown faces
                    if not employee_id:
                        # Skip saving multiple unknown faces (could be same person)
                        unknown_faces_count = sum(1 for face_data in violation_faces_data if not face_data['employee_id'])
                        if unknown_faces_count >= 1:  # Limit unknown faces to 1 per violation
                            logging.info(f"[FACE SKIP] Unknown face - already saved {unknown_faces_count} unknown face(s) in this violation")
                            continue
                    
                    # Create filename with recognition info
                    if employee_id:
                        face_filename = self.violation_faces_dir / f"violation_{violation_timestamp}_{employee_id}_{employee_name.replace(' ', '_')}_{self.violation_face_save_count:04d}.jpg"
                    else:
                        face_filename = self.violation_faces_dir / f"violation_{violation_timestamp}_UNKNOWN_{self.violation_face_save_count:04d}.jpg"
                    
                    # Actually save the image
                    success = cv2.imwrite(str(face_filename), face_region)
                    
                    if success:
                        # Add to saved faces tracker to prevent duplicates
                        if employee_id:
                            self.current_violation_saved_faces.add(employee_id)
                        
                        # Only add to list if file was successfully saved
                        violation_faces_data.append({
                            'file_path': str(face_filename),
                            'employee_id': employee_id,
                            'employee_name': employee_name,
                            'face_confidence': face_confidence
                        })
                        
                        # Only increment counter if file was saved
                        self.violation_face_save_count += 1
                        
                        if employee_id:
                            logging.info(f"[FACE SAVED] {employee_name} ({employee_id}) - Visibility >70% - Confidence: {face_confidence:.3f} - File: {face_filename.name}")
                        else:
                            logging.info(f"[FACE SAVED] Unknown person - Visibility >70% - Confidence: {face_confidence:.3f} - File: {face_filename.name}")
                    else:
                        logging.error(f"[FACE SAVE FAILED] Could not save face to {face_filename}")
                        
                except Exception as e:
                    logging.error(f"[FACE PROCESSING ERROR] {e}")
                    continue

        return violation_faces_data
    
    def reset_violation_state(self):
        """Reset violation-related state when violation ends"""
        self.current_violation_saved_faces.clear()
        self.violation_active = False
        self.no_hairnet_start_time = None
    
    def get_original_known_faces_for_violation(self, violation_faces_data):
        """
        Get original known face image paths for employees involved in violation
        Returns semicolon-separated string of original face image paths
        """
        original_face_paths = []
        
        for face_data in violation_faces_data:
            employee_id = face_data.get('employee_id')
            
            if employee_id and employee_id in self.known_names:
                # Find original face images for this employee
                employee_name = self.known_names[employee_id]
                
                # Look for the employee's folder in known_faces directory
                folder_name = f"{employee_id}_{employee_name.replace(' ', '_')}"
                person_folder = KNOWN_FACES_DIR / folder_name
                
                if person_folder.exists():
                    # Get first image from their known faces folder
                    image_files = list(person_folder.glob("*.jpg")) + list(person_folder.glob("*.png")) + list(person_folder.glob("*.jpeg"))
                    if image_files:
                        # Take the first image as the original known face
                        original_face_paths.append(str(image_files[0]))
                else:
                    # Try alternative folder naming patterns
                    for folder in KNOWN_FACES_DIR.iterdir():
                        if folder.is_dir() and (employee_id in folder.name or employee_name.replace(' ', '_') in folder.name):
                            image_files = list(folder.glob("*.jpg")) + list(folder.glob("*.png")) + list(folder.glob("*.jpeg"))
                            if image_files:
                                original_face_paths.append(str(image_files[0]))
                                break
        
        # Remove duplicates while preserving order
        unique_paths = []
        for path in original_face_paths:
            if path not in unique_paths:
                unique_paths.append(path)
        
        return ';'.join(unique_paths) if unique_paths else ''

    def _get_box_info(self, box):
        """Robustly extract id, coords, conf, cls from ultralytics box object/array."""
        # default fallbacks
        track_id = None
        try:
            # many ultralytics versions expose these fields as tensors
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(float, xyxy)
        except Exception:
            # fallback in case box is a numpy array
            vals = box[:4]
            x1, y1, x2, y2 = map(float, vals)

        # confidence
        try:
            conf = float(box.conf[0].item())
        except Exception:
            try:
                conf = float(box.conf)
            except Exception:
                conf = 0.0

        # class
        try:
            cls = int(box.cls[0].item())
        except Exception:
            try:
                cls = int(box.cls)
            except Exception:
                cls = -1

        # track id
        try:
            if hasattr(box, "id") and box.id is not None:
                try:
                    track_id = int(box.id[0].item())
                except Exception:
                    track_id = int(box.id)
        except Exception:
            track_id = None

        return track_id, x1, y1, x2, y2, conf, cls

    def update_face_tracks_and_count(self, frame):
        """
        DISABLED - No entry face tracking as requested
        Returns empty list to maintain compatibility
        """
        return []  # No entry face saving

    def detect_zone_only(self, frame):
        """
        CORRECTED VIOLATION LOGIC:
        1. Detect both hairnet and no_hairnet simultaneously
        2. Map face locations to hairnet/no_hairnet detections
        3. Only save faces that are associated with no_hairnet detections
        4. Check if faces are >70% visible
        5. Count as violation ONLY if no_hairnet faces are saved successfully
        6. Show hairnet annotations within compliance zone
        """
        current_time = time.time()

        # 1. Rate limiting
        if current_time - self.last_detection_time < self.detection_interval:
            frame_with_lines = self.draw_zone_lines(frame)
            if self.recording_violation_video:
                self.write_violation_frame(frame_with_lines)
            return frame_with_lines, [], False

        self.last_detection_time = current_time

        # 2. Prepare detection frame and zone area
        detection_frame = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
        zone_frame, crop_y_offset = self.crop_to_zone(detection_frame)
        if zone_frame.size == 0:
            frame_with_lines = self.draw_zone_lines(frame)
            return frame_with_lines, [], False

        frame_annotated = self.draw_zone_lines(frame.copy())
        frame_height, frame_width = frame.shape[:2]
        scale_x = frame_width / DETECTION_WIDTH
        scale_y = frame_height / DETECTION_HEIGHT

        violations = []
        no_hairnet_detected = False
        highest_confidence = 0.0
        violation_center_y = 0

        # Store hairnet and no_hairnet detections
        hairnet_boxes = []
        no_hairnet_boxes = []

        # 3. DETECT BOTH HAIRNET AND NO_HAIRNET
        hairnet_results = self.hairnet_model(zone_frame, verbose=False)[0]
        if len(hairnet_results.boxes.data):
            for box in hairnet_results.boxes.data.cpu().numpy():
                x1, y1, x2, y2, conf, cls = box
                conf = float(conf)
                if conf < CONFIDENCE_THRESHOLD:
                    continue

                class_id = int(cls)
                class_name = self.hairnet_class_names[class_id]

                orig_x1 = int(x1 * scale_x)
                orig_y1 = int((y1 + crop_y_offset) * scale_y)
                orig_x2 = int(x2 * scale_x)
                orig_y2 = int((y2 + crop_y_offset) * scale_y)
                center_y = (orig_y1 + orig_y2) // 2
                stream_center_y = center_y * STREAM_HEIGHT / frame_height

                if LINE_Y_MIN <= stream_center_y <= LINE_Y_MAX:
                    if class_name.lower() == "no_hairnet":
                        no_hairnet_boxes.append((x1, y1, x2, y2, conf))
                        cv2.rectangle(frame_annotated, (orig_x1, orig_y1), (orig_x2, orig_y2), (0, 0, 255), 3)
                        cv2.putText(frame_annotated, f"NO HAIRNET! {conf:.2f}", (orig_x1, orig_y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        no_hairnet_detected = True
                        if conf > highest_confidence:
                            highest_confidence = conf
                            violation_center_y = center_y
                        violations.append({
                            "type": "no_hairnet",
                            "confidence": conf,
                            "bbox": [orig_x1, orig_y1, orig_x2, orig_y2],
                            "center": [orig_x1, orig_y1],
                            "in_zone": True
                        })
                    elif class_name.lower() == "hairnet":
                        hairnet_boxes.append((x1, y1, x2, y2, conf))
                        # SHOW HAIRNET ANNOTATIONS WITHIN THE ZONE
                        cv2.rectangle(frame_annotated, (orig_x1, orig_y1), (orig_x2, orig_y2), (0, 255, 0), 2)
                        cv2.putText(frame_annotated, f"Hairnet {conf:.2f}", (orig_x1, orig_y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 4. IF NO HAIRNET DETECTED, DETECT FACES AND MAP TO NO_HAIRNET BOXES (NO FACE ANNOTATIONS)
        faces_associated_with_no_hairnet = []
        if no_hairnet_detected:
            face_results = self.face_model(zone_frame, verbose=False)[0]
            if len(face_results.boxes.data):
                for face_box in face_results.boxes.data.cpu().numpy():
                    face_x1, face_y1, face_x2, face_y2, face_conf, face_cls = face_box
                    face_conf = float(face_conf)
                    if face_conf < 0.5:
                        continue
                    
                    face_center_y = (face_y1 + face_y2) / 2.0 + crop_y_offset
                    stream_center_y_face = face_center_y * (STREAM_HEIGHT / DETECTION_HEIGHT)
                    
                    if LINE_Y_MIN <= stream_center_y_face <= LINE_Y_MAX:
                        # Check if this face overlaps with any NO_HAIRNET detection
                        face_associated_with_violation = False
                        
                        for no_hairnet_box in no_hairnet_boxes:
                            nh_x1, nh_y1, nh_x2, nh_y2, nh_conf = no_hairnet_box
                            
                            # Calculate overlap between face and no_hairnet detection
                            overlap_x1 = max(face_x1, nh_x1)
                            overlap_y1 = max(face_y1, nh_y1)
                            overlap_x2 = min(face_x2, nh_x2)
                            overlap_y2 = min(face_y2, nh_y2)
                            
                            if overlap_x1 < overlap_x2 and overlap_y1 < overlap_y2:
                                # Calculate overlap area
                                overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
                                face_area = (face_x2 - face_x1) * (face_y2 - face_y1)
                                
                                # If face overlaps with no_hairnet detection by at least 20%
                                if overlap_area / face_area >= 0.2:
                                    face_associated_with_violation = True
                                    break
                        
                        # Only process faces that are associated with no_hairnet detections
                        if face_associated_with_violation:
                            # Check if face has >70% visibility
                            face_y1_int = max(0, int(face_y1))
                            face_y2_int = min(zone_frame.shape[0], int(face_y2))
                            face_x1_int = max(0, int(face_x1))
                            face_x2_int = min(zone_frame.shape[1], int(face_x2))
                            
                            if face_y2_int > face_y1_int and face_x2_int > face_x1_int:
                                face_region = zone_frame[face_y1_int:face_y2_int, face_x1_int:face_x2_int]
                                if face_region.size > 0:
                                    # Check 70% visibility
                                    if self.is_face_sufficiently_visible(face_region, FACE_VISIBILITY_THRESHOLD):
                                        faces_associated_with_no_hairnet.append([face_x1, face_y1, face_x2, face_y2, face_conf, face_cls])
                                        # REMOVED FACE ANNOTATIONS - No drawing of face rectangles or labels

        # 5. DETERMINE VIOLATION STATUS
        valid_violation = no_hairnet_detected and len(faces_associated_with_no_hairnet) > 0

        if valid_violation:
            cv2.putText(frame_annotated, f"VALID VIOLATION: {len(faces_associated_with_no_hairnet)} no-hairnet faces >70% visible",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Start violation timer
            if self.no_hairnet_start_time is None:
                self.no_hairnet_start_time = current_time
                # REMOVED HOOTER TRIGGER FROM HERE - DON'T TRIGGER YET!
                
            elif (current_time - self.no_hairnet_start_time >= VIOLATION_TIME_SEC) and not self.violation_active:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # SAVE ONLY FACES ASSOCIATED WITH NO_HAIRNET DETECTIONS
                violation_faces_data = self.save_violation_faces(zone_frame, faces_associated_with_no_hairnet, timestamp, crop_y_offset)

                # COUNT VIOLATION ONLY IF NO_HAIRNET FACES WERE SUCCESSFULLY SAVED
                if violation_faces_data:
                    img_path = OUTPUT_DIR / f"violation_{timestamp}.jpg"
                    cv2.imwrite(str(img_path), frame_annotated)
                    
                    # START VIDEO RECORDING
                    video_path = self.start_violation_video_recording(timestamp)

                    # ONLY PROCESS IF VIDEO RECORDING STARTED SUCCESSFULLY
                    if video_path:
                        # ========== TRIGGER HOOTER FOR 10 SECONDS HERE ==========
                        # Only trigger hooter when violation is CONFIRMED and video is recording
                        if trigger_hooter_with_duration(HOOTER_DURATION):
                            self.hooter_active = True
                            self.hooter_last_triggered = current_time
                            logging.info(f"🚨 HOOTER ACTIVATED for {HOOTER_DURATION} seconds")
                            
                            # Schedule hooter state reset after duration
                            def reset_hooter_state():
                                self.hooter_active = False
                                logging.info("✅ HOOTER DEACTIVATED after duration")
                            
                            self.hooter_auto_off_timer = threading.Timer(HOOTER_DURATION, reset_hooter_state)
                            self.hooter_auto_off_timer.daemon = True
                            self.hooter_auto_off_timer.start()
                        # ========================================================
                        
                        best_face = max(violation_faces_data, key=lambda x: x['face_confidence'])
                        primary_employee_id = best_face.get('employee_id')
                        primary_employee_name = best_face.get('employee_name')
                        primary_face_confidence = float(best_face['face_confidence'])

                        violations_log.append(ViolationRecord(
                            timestamp=timestamp,
                            confidence=highest_confidence,
                            image_path=str(img_path),
                            center_y=violation_center_y
                        ))
                        self.violation_count += 1

                        # Prepare data strings
                        face_files = [face['file_path'] for face in violation_faces_data]
                        face_files_str = ';'.join(face_files) if face_files else ''
                        video_path_str = video_path
                        original_known_faces_str = self.get_original_known_faces_for_violation(violation_faces_data)

                        # CSV LOGGING
                        with open(self.log_file, 'a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                timestamp,
                                primary_employee_id or 'Unknown',
                                primary_employee_name or 'Unknown',
                                f"{highest_confidence:.2f}",
                                f"{primary_face_confidence:.3f}",
                                str(img_path),
                                face_files_str,
                                video_path_str,
                                original_known_faces_str
                            ])

                        # DATABASE LOGGING
                        try:
                            save_violation_to_database(
                                timestamp=timestamp,
                                employee_id=primary_employee_id,
                                employee_name=primary_employee_name,
                                confidence=highest_confidence,
                                face_confidence=primary_face_confidence,
                                violation_image=str(img_path),
                                violation_faces=face_files_str,
                                violation_video=video_path_str,
                                original_known_faces=original_known_faces_str
                            )
                        except Exception as db_error:
                            logging.error(f"Database save failed, but CSV saved: {db_error}")

                        self.violation_active = True
                        print(f"[VIOLATION COUNTED] {primary_employee_name} ({primary_employee_id}) – {len(face_files)} no-hairnet faces >70% visible – Total violations: {self.violation_count}")
                    else:
                        print("[VIDEO RECORDING FAILED] Not counting as violation - video recording failed to start")
                        cv2.putText(frame_annotated, "VIDEO RECORDING FAILED - NOT COUNTING",
                                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                else:
                    print("[NO VIOLATION] No-hairnet faces detected but <70% visible or failed to save - Not counting as violation")
                    cv2.putText(frame_annotated, "NO-HAIRNET FACES <70% VISIBLE - NOT COUNTING",
                                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            # Reset violation state when no valid violation
            if no_hairnet_detected and not faces_associated_with_no_hairnet:
                cv2.putText(frame_annotated, "NO NO-HAIRNET FACES >70% VISIBLE - Not counting as violation",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            elif not no_hairnet_detected:
                cv2.putText(frame_annotated, "ALL PERSONNEL COMPLIANT - No violations detected",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Turn off hooter when violation clears (OPTIONAL - comment out if you want hooter to always complete 10 seconds)
            if self.hooter_active:
                # Only turn off if hooter was triggered by this violation cycle
                if self.violation_active:
                    if trigger_hooter_off():
                        self.hooter_active = False
                        if self.hooter_auto_off_timer:
                            self.hooter_auto_off_timer.cancel()
                        logging.info("✅ HOOTER DEACTIVATED - Violation cleared before duration")

            self.no_hairnet_start_time = None
            if self.violation_active:
                self.reset_violation_state()

        # 6. Continue video recording if active
        if self.recording_violation_video:
            self.write_violation_frame(frame_annotated)

        return frame_annotated, violations, valid_violation
    
    def draw_zone_lines(self, frame):
        """Draw the non-compliance zone lines on the frame"""
        frame_height, frame_width = frame.shape[:2]
        
        # Convert zone coordinates from stream resolution to current frame resolution
        zone_y_min_scaled = int(LINE_Y_MIN * frame_height / STREAM_HEIGHT)
        zone_y_max_scaled = int(LINE_Y_MAX * frame_height / STREAM_HEIGHT)
        
        # Ensure lines are within frame bounds
        zone_y_min_scaled = max(0, min(frame_height - 1, zone_y_min_scaled))
        zone_y_max_scaled = max(0, min(frame_height - 1, zone_y_max_scaled))
        
        # Draw zone lines in bright blue for visibility
        cv2.line(frame, (0, zone_y_min_scaled), (frame_width, zone_y_min_scaled), (255, 0, 0), 4)
        cv2.line(frame, (0, zone_y_max_scaled), (frame_width, zone_y_max_scaled), (255, 0, 0), 4)
        
        # Add zone label
        cv2.putText(frame, "NON-COMPLIANCE ZONE", (10, zone_y_max_scaled + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 3)
        
        # Add zone dimensions info
        cv2.putText(frame, f"Zone: {LINE_Y_MIN}-{LINE_Y_MAX}px", (10, zone_y_min_scaled - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        return frame

# ---------- OPTIMIZED THREADING SYSTEM ----------
class OptimizedProcessor:
    def __init__(self, detector):
        self.detector = detector
        self.processing_active = False
        self.detection_thread = None
        self.last_frame_time = 0
        
    def start(self):
        """Start optimized processing thread"""
        if self.processing_active:
            return
            
        self.processing_active = True
        self.detection_thread = threading.Thread(target=self._detection_worker, daemon=True)
        self.detection_thread.start()
        print("✅ Optimized detection thread started")
    
    def stop(self):
        """Stop processing thread"""
        self.processing_active = False
        if self.detection_thread and self.detection_thread.is_alive():
            self.detection_thread.join(timeout=2.0)
        print("🛑 Detection thread stopped")
    
    def _detection_worker(self):
        """Optimized detection worker thread"""
        global display_frame, current_violations
        
        while self.processing_active and not stop_event.is_set():
            try:
                frame_data = detection_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if frame_data is None:
                detection_queue.task_done()
                break

            frame, timestamp = frame_data
            try:
                if self.detector:
                    # zone detection (hairnet) + annotated frame (NO FACE ANNOTATIONS)
                    processed_frame, violations, zone_active = self.detector.detect_zone_only(frame)
                    current_violations = violations

                    # Run face tracking & entry counting on the original stream frame (NO ANNOTATION)
                    saved_entries = self.detector.update_face_tracks_and_count(frame)

                    # Show entry count info only (no face annotations in the frame)
                    if saved_entries:
                        cv2.putText(processed_frame, f"New entries saved: {len(saved_entries)}", (10,70),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

                    # thread-safe update of display frame
                    with display_frame_lock:
                        display_frame = processed_frame.copy()
            except Exception as e:
                logging.exception(f"Detection worker error: {e}")
            finally:
                detection_queue.task_done()

# ---------- OPTIMIZED VIDEO PROCESSING ----------
def optimized_frame_reader():
    """Optimized frame reading and processing with video buffer"""
    global cap, display_frame, video_frame_buffer
    
    frame_count = 0
    last_stream_time = 0
    stream_interval = 1.0 / STREAM_FPS
    
    while not stop_event.is_set() and cap and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            logging.warning("Failed to read frame")
            time.sleep(0.1)
            continue
        
        current_time = time.time()
        frame_count += 1
        
        # Resize frame for consistent processing
        frame = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))
        
        # MAINTAIN VIDEO BUFFER FOR VIOLATION RECORDING
        with video_buffer_lock:
            video_frame_buffer.append(frame.copy())
            
            # Keep only last N frames for pre-violation recording
            if len(video_frame_buffer) > MAX_BUFFER_FRAMES:
                video_frame_buffer.pop(0)  # Remove oldest frame
        
        # Add to detection queue (skip if queue is full)
        if frame_count % FRAME_SKIP == 0:
            try:
                detection_queue.put((frame.copy(), current_time), block=False)
            except queue.Full:
                # Drop oldest frame then try once
                try:
                    _ = detection_queue.get_nowait()
                    detection_queue.put((frame.copy(), current_time), block=False)
                except Exception:
                    pass
        
        # Update display frame for streaming if none
        if current_time - last_stream_time >= stream_interval:
            with display_frame_lock:
                if display_frame is None:
                    display_frame = frame.copy()
            last_stream_time = current_time
        
        # Control frame rate
        time.sleep(0.005)  # short sleep to avoid tight loop

# ---------- DETECTOR AND PROCESSOR INSTANCES ----------
detector = None
processor = None

def initialize_detector():
    global detector, processor
    try:
        if detector is not None:
            logging.info("Detector already initialized")
            return True
        detector = OptimizedHairnetDetector()
        processor = OptimizedProcessor(detector)
        logging.info("✅ Optimized detector initialized")
        return True
    except Exception as e:
        logging.exception(f"❌ Detector initialization failed: {e}")
        return False

def initialize_video():
    global cap
    try:
        cap = cv2.VideoCapture(RTSP_URL)
        if cap.isOpened():
            # Optimize capture settings
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize latency
            cap.set(cv2.CAP_PROP_FPS, 25)  # Set reasonable FPS
            print(f"✅ RTSP stream opened: {RTSP_URL}")
            return True
        else:
            print("❌ RTSP failed, trying webcam...")
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                print("✅ Webcam opened as fallback")
                return True
            else:
                print("❌ No video source available")
                return False
    except Exception as e:
        print(f"❌ Video initialization error: {e}")
        return False
    

def calculate_eye_angle(left_eye, right_eye):
    """Calculate angle between eyes for face alignment"""
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = math.atan2(dy, dx) * 180.0 / math.pi
    return angle

def align_face_by_eyes(image, left_eye, right_eye, face_size=FACE_INPUT_SIZE):
    """
    Align face based on eye positions and resize to consistent size
    Args:
        image: PIL Image or numpy array
        left_eye: (x, y) coordinates of left eye
        right_eye: (x, y) coordinates of right eye
        face_size: target face size (default 112x112)
    Returns:
        Aligned and resized face image as PIL Image
    """
    try:
        # Convert to PIL if numpy array
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Calculate eye distance and angle
        eye_distance = np.sqrt((right_eye[0] - left_eye[0])**2 + (right_eye[1] - left_eye[1])**2)
        
        # Skip alignment if eyes are too close (likely detection error)
        if eye_distance < EYE_ALIGNMENT_THRESHOLD:
            # Just resize without alignment
            return image.resize((face_size, face_size), Image.LANCZOS)
        
        # Calculate rotation angle
        angle = calculate_eye_angle(left_eye, right_eye)
        
        # Calculate face center (midpoint between eyes)
        face_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
        
        # Rotate image to align eyes horizontally
        aligned_image = image.rotate(-angle, center=face_center, expand=True, fillcolor=(128, 128, 128))
        
        # Calculate desired eye positions in aligned image
        # Standard face template: eyes at 30% and 70% of width, 40% of height
        desired_left_eye = (face_size * 0.3, face_size * 0.4)
        desired_right_eye = (face_size * 0.7, face_size * 0.4)
        desired_eye_distance = desired_right_eye[0] - desired_left_eye[0]
        
        # Calculate scale factor
        scale = desired_eye_distance / eye_distance
        
        # Calculate translation to center the face
        # After rotation, recalculate eye positions
        rotated_width, rotated_height = aligned_image.size
        new_face_center = (rotated_width / 2, rotated_height / 2)
        
        # Calculate crop/resize parameters
        crop_size = int(face_size / scale)
        
        # Center crop around face
        left = max(0, int(new_face_center[0] - crop_size / 2))
        top = max(0, int(new_face_center[1] - crop_size / 2))
        right = min(rotated_width, left + crop_size)
        bottom = min(rotated_height, top + crop_size)
        
        # Crop and resize to final size
        cropped_face = aligned_image.crop((left, top, right, bottom))
        final_face = cropped_face.resize((face_size, face_size), Image.LANCZOS)
        
        return final_face
        
    except Exception as e:
        logging.warning(f"Face alignment failed, using simple resize: {e}")
        # Fallback: simple resize without alignment
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return image.resize((face_size, face_size), Image.LANCZOS)

def setup_face_recognition(self):
        """Initialize enhanced face recognition with alignment and FaceNet"""
        try:
            print("🔍 Initializing enhanced face recognition with alignment...")
            
            # Initialize MTCNN for face detection, landmark detection, and cropping
            self.mtcnn = MTCNN(
                image_size=FACE_ALIGN_SIZE,  # 160x160 for initial processing
                margin=20,  # Margin around detected face
                min_face_size=40,  # Minimum face size to detect
                thresholds=[0.6, 0.7, 0.7],  # P-Net, R-Net, O-Net thresholds
                factor=0.709, 
                post_process=False,  # We'll do our own preprocessing
                device=device,
                keep_all=False,  # Only keep the best face detection
                select_largest=True  # Select the largest face if multiple detected
            )
            
            # Initialize InceptionResnetV1 (FaceNet) for face embeddings
            self.resnet = InceptionResnetV1(
                pretrained='vggface2',  # Pre-trained on VGGFace2 dataset
                classify=False,  # Use as feature extractor, not classifier
                device=device
            ).eval()
            
            # Load or create face embeddings database with alignment
            self.load_known_faces_with_alignment()
            
            print(f"✅ Enhanced face recognition initialized with {len(self.known_embeddings)} known faces")
            print("🎯 Features: Face alignment, 112x112 normalization, FaceNet embeddings, Cosine similarity")
            
        except Exception as e:
            print(f"❌ Enhanced face recognition initialization failed: {e}")
            self.mtcnn = None
            self.resnet = None
            self.known_embeddings = {}
            self.known_names = {}

def recognize_face_with_alignment(self, face_image):
        """
        Enhanced face recognition with alignment and cosine similarity
        Args:
            face_image: OpenCV image (BGR)
        Returns: 
            (employee_id, employee_name, cosine_similarity_score) or (None, "Unknown", 0.0)
        """
        if self.mtcnn is None or self.resnet is None or not self.known_embeddings:
            return None, "Unknown", 0.0
        
        try:
            # Check basic face quality first
            if not self.is_face_sufficiently_visible(face_image):
                return None, "Unknown", 0.0
            
            # Convert BGR to RGB and create PIL image
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(face_rgb)
            
            # Detect face and landmarks
            boxes, probs, landmarks = self.mtcnn.detect(pil_image, landmarks=True)
            
            if boxes is None or len(boxes) == 0 or landmarks is None:
                return None, "Unknown", 0.0
            
            # Use best detection
            box = boxes[0]
            landmark = landmarks[0]
            prob = probs[0]
            
            if prob < FACE_DETECTION_CONFIDENCE:
                return None, "Unknown", 0.0
            
            # Extract eye positions
            left_eye = (landmark[0][0], landmark[0][1])
            right_eye = (landmark[1][0], landmark[1][1])
            
            # Apply face alignment and resize to 112x112
            aligned_face = align_face_by_eyes(pil_image, left_eye, right_eye, FACE_INPUT_SIZE)
            
            # Preprocess for FaceNet
            face_tensor = preprocess_face_for_facenet(aligned_face)
            
            if face_tensor is None:
                return None, "Unknown", 0.0
            
            # Generate embedding
            with torch.no_grad():
                embedding = self.resnet(face_tensor).detach().cpu().numpy().flatten()
                # L2 normalize
                embedding = embedding / np.linalg.norm(embedding)
            
            # Find best match using cosine similarity
            best_match_id = None
            best_match_name = "Unknown"
            best_similarity = 0.0
            
            for employee_id, known_embedding in self.known_embeddings.items():
                similarity = calculate_cosine_similarity(embedding, known_embedding)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = employee_id
                    best_match_name = self.known_names.get(employee_id, employee_id)
            
            # Check if match is good enough (cosine similarity threshold)
            cosine_threshold = 0.6  # Adjusted threshold for cosine similarity
            if best_similarity >= cosine_threshold:
                return best_match_id, best_match_name, best_similarity
            else:
                return None, "Unknown", best_similarity
                
        except Exception as e:
            print(f"⚠️ Enhanced face recognition error: {e}")
            return None, "Unknown", 0.0

def load_known_faces_with_alignment(self):
        """Load known face embeddings with face alignment and consistent preprocessing"""
        self.known_embeddings = {}
        self.known_names = {}
        
        embeddings_file = KNOWN_FACES_DIR / f"aligned_face_embeddings_{FACE_INPUT_SIZE}.pkl"
        cached_data = {}
        
        # Try to load cached embeddings
        if embeddings_file.exists():
            try:
                with open(embeddings_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    print(f"📁 Found cached aligned embeddings: {len(cached_data.get('embeddings', {}))}")
            except Exception as e:
                print(f"⚠️ Failed to load cached aligned embeddings: {e}")
                cached_data = {}
        
        # Always scan folders for new/updated faces
        print("🔄 Scanning faces with alignment and FaceNet processing...")
        
        current_folders = set()
        current_images = {}
        needs_update = False
        
        # Scan all person folders
        for person_folder in KNOWN_FACES_DIR.iterdir():
            if not person_folder.is_dir():
                continue
                
            folder_name = person_folder.name
            current_folders.add(folder_name)
            
            # Get all image files
            image_files = set()
            for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
                image_files.update([f.name for f in person_folder.glob(ext)])
            
            current_images[folder_name] = image_files
        
        # Check for changes (same logic as before)
        cached_folders = set(cached_data.get('folder_structure', {}).keys()) if cached_data else set()
        cached_images = cached_data.get('folder_structure', {}) if cached_data else {}
        
        # Check for new/updated folders
        new_folders = current_folders - cached_folders
        if new_folders or not cached_data:
            needs_update = True
        
        for folder in current_folders.intersection(cached_folders):
            if current_images[folder] != set(cached_images.get(folder, [])):
                needs_update = True
                break
        
        # Load cached or process folders
        if not needs_update and cached_data:
            self.known_embeddings = cached_data.get('embeddings', {})
            self.known_names = cached_data.get('names', {})
            print(f"✅ Using cached aligned embeddings - no changes detected")
            return
        
        print(f"🔄 Processing faces with alignment (changes detected)...")
        
        # Start with cached embeddings for unchanged folders
        if cached_data:
            self.known_embeddings = cached_data.get('embeddings', {})
            self.known_names = cached_data.get('names', {})
        
        # Process new/changed folders
        folders_to_process = list(new_folders) if cached_data else list(current_folders)
        
        if cached_data:
            for folder in current_folders.intersection(cached_folders):
                if current_images[folder] != set(cached_images.get(folder, [])):
                    folders_to_process.append(folder)
        
        # Process folders with alignment
        for folder_name in folders_to_process:
            person_folder = KNOWN_FACES_DIR / folder_name
            if not person_folder.exists():
                continue
                
            print(f"🎯 Processing with alignment: {folder_name}")
            
            # Parse folder name
            try:
                parts = folder_name.split('_', 1)
                if len(parts) == 2:
                    employee_id = parts[0]
                    employee_name = parts[1].replace('_', ' ')
                else:
                    employee_id = folder_name
                    employee_name = folder_name
            except:
                employee_id = folder_name
                employee_name = folder_name
            
            # Process images with alignment
            person_embeddings = []
            image_files = []
            for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
                image_files.extend(list(person_folder.glob(ext)))
            
            successful_alignments = 0
            for img_path in image_files:
                try:
                    # Load image
                    img = Image.open(img_path).convert('RGB')
                    
                    # Detect face and landmarks with MTCNN
                    boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)
                    
                    if boxes is not None and len(boxes) > 0 and landmarks is not None:
                        # Use the best detection (first one, since select_largest=True)
                        box = boxes[0]
                        landmark = landmarks[0]
                        prob = probs[0]
                        
                        if prob > 0.8:  # High confidence face detection
                            # Extract eye positions from landmarks
                            # MTCNN landmarks: [left_eye, right_eye, nose, mouth_left, mouth_right]
                            left_eye = (landmark[0][0], landmark[0][1])   # Left eye
                            right_eye = (landmark[1][0], landmark[1][1])  # Right eye
                            
                            # Crop face region with margin
                            x1, y1, x2, y2 = box.astype(int)
                            margin = 20
                            face_img = img.crop((
                                max(0, x1-margin), 
                                max(0, y1-margin), 
                                min(img.width, x2+margin), 
                                min(img.height, y2+margin)
                            ))
                            
                            # Adjust eye coordinates for cropped image
                            crop_left_eye = (left_eye[0] - max(0, x1-margin), left_eye[1] - max(0, y1-margin))
                            crop_right_eye = (right_eye[0] - max(0, x1-margin), right_eye[1] - max(0, y1-margin))
                            
                            # Apply face alignment and resize to 112x112
                            aligned_face = align_face_by_eyes(face_img, crop_left_eye, crop_right_eye, FACE_INPUT_SIZE)
                            
                            # Preprocess for FaceNet
                            face_tensor = preprocess_face_for_facenet(aligned_face)
                            
                            if face_tensor is not None:
                                # Generate embedding with FaceNet
                                with torch.no_grad():
                                    embedding = self.resnet(face_tensor).detach().cpu().numpy().flatten()
                                    # L2 normalize embedding (standard for FaceNet)
                                    embedding = embedding / np.linalg.norm(embedding)
                                    person_embeddings.append(embedding)
                                    successful_alignments += 1
                    
                except Exception as e:
                    print(f"⚠️ Error processing with alignment {img_path}: {e}")
                    continue
            
            if person_embeddings:
                # Average embeddings for this person (L2 normalized)
                avg_embedding = np.mean(person_embeddings, axis=0)
                avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)  # Normalize final embedding
                
                self.known_embeddings[employee_id] = avg_embedding
                self.known_names[employee_id] = employee_name
                print(f"✅ Aligned processing: {employee_name} ({employee_id}) - {successful_alignments}/{len(image_files)} faces aligned")
            else:
                print(f"⚠️ No alignable faces found for {folder_name}")
        
        # Update cache
        if self.known_embeddings:
            try:
                cache_data = {
                    'embeddings': self.known_embeddings,
                    'names': self.known_names,
                    'folder_structure': current_images,
                    'last_updated': datetime.now().isoformat(),
                    'alignment_enabled': True,
                    'face_size': FACE_INPUT_SIZE,
                    'model': 'FaceNet_aligned'
                }
                with open(embeddings_file, 'wb') as f:
                    pickle.dump(cache_data, f)
                print(f"💾 Updated aligned embeddings cache with {len(self.known_embeddings)} employees")
            except Exception as e:
                print(f"⚠️ Failed to update aligned cache: {e}")
        
        print(f"✅ Aligned face loading complete: {len(self.known_embeddings)} employees ready")

def get_actual_violation_video_count(self):
    """Get count of actually saved violation videos"""
    if VIOLATION_VIDEO_DIR.exists():
        return len(list(VIOLATION_VIDEO_DIR.glob("*.mp4")))
    return 0

def preprocess_face_for_facenet(face_image):
    """
    Preprocess face image for FaceNet model
    Args:
        face_image: PIL Image (112x112)
    Returns:
        Normalized tensor ready for FaceNet
    """
    try:
        # Convert to tensor and normalize to [-1, 1] range (FaceNet standard)
        face_tensor = torch.tensor(np.array(face_image)).permute(2, 0, 1).float()
        face_tensor = (face_tensor - 127.5) / 128.0  # Normalize to [-1, 1]
        face_tensor = face_tensor.unsqueeze(0)  # Add batch dimension
        return face_tensor.to(device)
    except Exception as e:
        logging.error(f"Face preprocessing error: {e}")
        return None

def calculate_cosine_similarity(embedding1, embedding2):
    """
    Calculate cosine similarity between two face embeddings
    Returns similarity score between 0 and 1 (1 = identical)
    """
    try:
        # Ensure embeddings are 2D arrays
        if embedding1.ndim == 1:
            embedding1 = embedding1.reshape(1, -1)
        if embedding2.ndim == 1:
            embedding2 = embedding2.reshape(1, -1)
        
        # Calculate cosine similarity
        similarity = cosine_similarity(embedding1, embedding2)[0, 0]
        
        # Convert to 0-1 range (cosine similarity is -1 to 1)
        similarity = (similarity + 1) / 2
        
        return max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
        
    except Exception as e:
        logging.error(f"Cosine similarity calculation error: {e}")
        return 0.0

# ---------- ADD DATABASE CONNECTION AND TABLE CREATION FUNCTIONS --------------------
def create_db_connection():
    """Create database connection"""
    try:
        connection = pymysql.connect(**DB_CONFIG)
        return connection
    except Exception as e:
        logging.error(f"Database connection failed: {e}")
        return None

def create_violations_table():
    """Create violations table if not exists"""
    connection = create_db_connection()
    if not connection:
        return False
    
    try:
        with connection.cursor() as cursor:
            create_table_sql = """
            CREATE TABLE IF NOT EXISTS violations (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp VARCHAR(20) NOT NULL,
                employee_id VARCHAR(50) DEFAULT 'Unknown',
                employee_name VARCHAR(100) DEFAULT 'Unknown',
                confidence DECIMAL(4,2) NOT NULL,
                face_confidence DECIMAL(6,3) NOT NULL,
                violation_image TEXT,
                violation_faces TEXT,
                violation_video TEXT,
                original_known_faces TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_timestamp (timestamp),
                INDEX idx_employee_id (employee_id),
                INDEX idx_created_at (created_at)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
            """
            cursor.execute(create_table_sql)
            connection.commit()
            logging.info("✅ Violations table created/verified successfully")
            return True
    except Exception as e:
        logging.error(f"❌ Failed to create violations table: {e}")
        return False
    finally:
        connection.close()

def save_violation_to_database(timestamp, employee_id, employee_name, confidence, 
                             face_confidence, violation_image, violation_faces, 
                             violation_video, original_known_faces):
    """Save violation record to database"""
    connection = create_db_connection()
    if not connection:
        return False
    
    try:
        with connection.cursor() as cursor:
            insert_sql = """
            INSERT INTO violations 
            (timestamp, employee_id, employee_name, confidence, face_confidence, 
             violation_image, violation_faces, violation_video, original_known_faces)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            cursor.execute(insert_sql, (
                timestamp, employee_id or 'Unknown', employee_name or 'Unknown',
                float(confidence), float(face_confidence), violation_image or '',
                violation_faces or '', violation_video or '', original_known_faces or ''
            ))
            connection.commit()
            logging.info(f"✅ Violation saved to database: {employee_name} ({employee_id})")
            return True
    except Exception as e:
        logging.error(f"❌ Failed to save violation to database: {e}")
        return False
    finally:
        connection.close()


# Hooter Control Function

def trigger_hooter_on():
    """Turn hooter ON via relay"""
    if not HOOTER_ENABLED:
        return False
    
    try:
        response = requests.get(HOOTER_ON_URL, timeout=HOOTER_TIMEOUT)
        response.raise_for_status()
        logging.info(f"✅ Hooter ON - Status: {response.status_code}")
        return True
    except requests.exceptions.RequestException as e:
        logging.error(f"❌ Hooter ON failed: {e}")
        return False

def trigger_hooter_off():
    """Turn hooter OFF via relay"""
    if not HOOTER_ENABLED:
        return False
    
    try:
        response = requests.get(HOOTER_OFF_URL, timeout=HOOTER_TIMEOUT)
        response.raise_for_status()
        logging.info(f"✅ Hooter OFF - Status: {response.status_code}")
        return True
    except requests.exceptions.RequestException as e:
        logging.error(f"❌ Hooter OFF failed: {e}")
        return False

def trigger_hooter_with_duration(duration=HOOTER_DURATION):
    """
    Turn hooter ON for specified duration, then automatically turn OFF
    Args:
        duration: Duration in seconds (default: 10 seconds)
    """
    if not HOOTER_ENABLED:
        return False
    
    try:
        # Turn hooter ON
        if not trigger_hooter_on():
            return False
        
        logging.info(f"🚨 Hooter will sound for {duration} seconds")
        
        # Schedule automatic OFF after duration
        timer = threading.Timer(duration, trigger_hooter_off)
        timer.daemon = True
        timer.start()
        
        return True
        
    except Exception as e:
        logging.error(f"❌ Hooter duration control failed: {e}")
        # Try to turn off hooter in case of error
        trigger_hooter_off()
        return False


# ---------- CONNECTION MANAGER ----------
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"WebSocket connected. Total: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            print(f"WebSocket disconnected. Total: {len(self.active_connections)}")
    
    async def broadcast(self, message: dict):
        if not self.active_connections:
            return
            
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(json.dumps(message))
            except Exception:
                disconnected.append(connection)
        
        for conn in disconnected:
            self.disconnect(conn)

manager = ConnectionManager()

# ---------- FASTAPI ROUTES AND UI ----------

@app.get("/video_feed")
def optimized_video_feed():
    """Optimized video streaming with minimal latency"""
    def generate():
        while detection_active:
            with display_frame_lock:
                if display_frame is not None:
                    frame = display_frame.copy()
                else:
                    # Fallback: read directly from camera
                    if cap and cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            time.sleep(0.03)
                            continue
                        frame = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))
                    else:
                        time.sleep(0.03)
                        continue
            
            # Fast JPEG encoding
            encode_params = [
                cv2.IMWRITE_JPEG_QUALITY, 85,
                cv2.IMWRITE_JPEG_OPTIMIZE, 1
            ]
            
            _, buffer = cv2.imencode('.jpg', frame, encode_params)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            time.sleep(1.0 / STREAM_FPS)  # Control streaming FPS
    
    return StreamingResponse(generate(), media_type='multipart/x-mixed-replace; boundary=frame')

@app.get("/", response_class=HTMLResponse)
async def get_homepage():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Hairnet Detection System - AI-Powered Safety Monitoring</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }

            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                color: #333;
                overflow-x: hidden;
            }

            .container {
                max-width: 1600px;
                margin: 0 auto;
                padding: 20px;
                position: relative;
            }

            .header {
                text-align: center;
                color: white;
                margin-bottom: 40px;
                animation: fadeInDown 0.8s ease-out;
            }

            .header h1 {
                font-size: 3.5rem;
                font-weight: 700;
                margin-bottom: 10px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
                background: linear-gradient(45deg, #fff, #f0f8ff);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }

            .header h2 {
                font-size: 1.5rem;
                font-weight: 300;
                opacity: 0.9;
                margin-bottom: 20px;
            }

            .face-based-notice {
                background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
                border: 2px solid #1976d2;
                border-radius: 15px;
                padding: 20px;
                margin: 20px 0;
                text-align: center;
                color: #1976d2;
                font-weight: 600;
                font-size: 1.1rem;
                box-shadow: 0 8px 32px rgba(25, 118, 210, 0.2);
                animation: pulse 2s infinite;
                backdrop-filter: blur(10px);
            }

            .main-content {
                display: grid;
                grid-template-columns: 2fr 1fr;
                gap: 30px;
                margin-bottom: 30px;
                animation: fadeInUp 0.8s ease-out 0.2s both;
            }

            .video-section {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(20px);
                border-radius: 20px;
                padding: 25px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.2);
                position: relative;
                overflow: hidden;
                border: 1px solid rgba(255, 255, 255, 0.2);
            }

            .video-section::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 4px;
                background: linear-gradient(90deg, #667eea, #764ba2, #667eea);
                background-size: 200% 100%;
                animation: shimmer 2s linear infinite;
            }

            .stats-section {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(20px);
                border-radius: 20px;
                padding: 25px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.2);
                position: relative;
                border: 1px solid rgba(255, 255, 255, 0.2);
            }

            .section-title {
                font-size: 1.5rem;
                font-weight: 600;
                margin-bottom: 20px;
                color: #333;
                display: flex;
                align-items: center;
                gap: 10px;
            }

            .section-title .icon {
                font-size: 1.8rem;
                background: linear-gradient(45deg, #667eea, #764ba2);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }

            #videoFeed {
                width: 100%;
                height: auto;
                border-radius: 15px;
                border: 3px solid #e0e0e0;
                max-height: 500px;
                object-fit: contain;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
            }

            #videoFeed:hover {
                transform: scale(1.02);
                box-shadow: 0 15px 40px rgba(0,0,0,0.2);
            }

            .status-card {
                display: flex;
                align-items: center;
                margin: 15px 0;
                padding: 15px;
                border-radius: 12px;
                background: rgba(245, 245, 245, 0.8);
                backdrop-filter: blur(10px);
                transition: all 0.3s ease;
                border: 1px solid rgba(0,0,0,0.1);
            }

            .status-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px rgba(0,0,0,0.1);
            }

            .status-dot {
                width: 16px;
                height: 16px;
                border-radius: 50%;
                margin-right: 15px;
                position: relative;
                box-shadow: 0 0 15px rgba(0,0,0,0.3);
            }

            .status-dot::before {
                content: '';
                position: absolute;
                top: -2px;
                left: -2px;
                right: -2px;
                bottom: -2px;
                border-radius: 50%;
                background: inherit;
                opacity: 0.3;
                animation: pulse 2s infinite;
            }

            .status-active { background: #4CAF50; }
            .status-violation { 
                background: #f44336; 
                animation: alertPulse 1s infinite alternate;
            }
            .status-inactive { background: #9E9E9E; }

            .violation-count {
                font-size: 3rem;
                font-weight: 700;
                color: #f44336;
                text-align: center;
                margin: 25px 0;
                padding: 25px;
                background: linear-gradient(135deg, #ffebee 0%, #fce4ec 100%);
                border-radius: 15px;
                border: 2px solid #f44336;
                position: relative;
                overflow: hidden;
                box-shadow: 0 10px 30px rgba(244, 67, 54, 0.2);
            }

            .violation-count::before {
                content: '';
                position: absolute;
                top: 0;
                left: -100%;
                width: 100%;
                height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
                animation: slideIn 3s infinite;
            }

            .violation-subtitle {
                font-size: 0.9rem;
                color: #666;
                margin-top: 10px;
                font-weight: 400;
            }

            .stats-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 15px;
                margin: 20px 0;
            }

            .stat-item {
                background: rgba(255, 255, 255, 0.7);
                padding: 15px;
                border-radius: 10px;
                text-align: center;
                border: 1px solid rgba(0,0,0,0.1);
                transition: all 0.3s ease;
            }

            .stat-item:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            }

            .stat-number {
                font-size: 2rem;
                font-weight: 700;
                color: #667eea;
                display: block;
            }

            .stat-label {
                font-size: 0.9rem;
                color: #666;
                margin-top: 5px;
            }

            .controls {
                text-align: center;
                margin: 30px 0;
                animation: fadeInUp 0.8s ease-out 0.4s both;
            }

            .btn {
                background: linear-gradient(135deg, #4CAF50, #45a049);
                color: white;
                border: none;
                padding: 15px 30px;
                border-radius: 12px;
                cursor: pointer;
                font-size: 16px;
                font-weight: 600;
                margin: 0 10px 10px 0;
                transition: all 0.3s ease;
                box-shadow: 0 8px 20px rgba(76, 175, 80, 0.3);
                position: relative;
                overflow: hidden;
            }

            .btn::before {
                content: '';
                position: absolute;
                top: 0;
                left: -100%;
                width: 100%;
                height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
                transition: left 0.5s;
            }

            .btn:hover {
                transform: translateY(-3px);
                box-shadow: 0 12px 30px rgba(76, 175, 80, 0.4);
            }

            .btn:hover::before {
                left: 100%;
            }

            .btn-stop { 
                background: linear-gradient(135deg, #f44336, #da190b);
                box-shadow: 0 8px 20px rgba(244, 67, 54, 0.3);
            }

            .btn-stop:hover { 
                box-shadow: 0 12px 30px rgba(244, 67, 54, 0.4);
            }

            .btn-secondary {
                background: linear-gradient(135deg, #2196F3, #1976D2);
                box-shadow: 0 8px 20px rgba(33, 150, 243, 0.3);
            }

            .btn-secondary:hover {
                box-shadow: 0 12px 30px rgba(33, 150, 243, 0.4);
            }

            .btn-warning {
                background: linear-gradient(135deg, #FF9800, #F57C00);
                box-shadow: 0 8px 20px rgba(255, 152, 0, 0.3);
            }

            .btn-warning:hover {
                box-shadow: 0 12px 30px rgba(255, 152, 0, 0.4);
            }

            .violation-details {
                margin-top: 20px;
                padding: 15px;
                background: rgba(249, 249, 249, 0.8);
                border-radius: 10px;
                border: 1px solid #e0e0e0;
                backdrop-filter: blur(10px);
                transition: all 0.3s ease;
            }

            .footer {
                text-align: center;
                color: white;
                margin-top: 40px;
                opacity: 0.8;
                animation: fadeIn 1s ease-out 0.6s both;
            }

            /* Animations */
            @keyframes fadeInDown {
                from { opacity: 0; transform: translateY(-30px); }
                to { opacity: 1; transform: translateY(0); }
            }

            @keyframes fadeInUp {
                from { opacity: 0; transform: translateY(30px); }
                to { opacity: 1; transform: translateY(0); }
            }

            @keyframes fadeIn {
                from { opacity: 0; }
                to { opacity: 1; }
            }

            @keyframes pulse {
                0%, 100% { transform: scale(1); opacity: 1; }
                50% { transform: scale(1.05); opacity: 0.8; }
            }

            @keyframes alertPulse {
                0% { box-shadow: 0 0 15px rgba(244, 67, 54, 0.5); }
                100% { box-shadow: 0 0 25px rgba(244, 67, 54, 0.8); }
            }

            @keyframes shimmer {
                0% { background-position: -200% 0; }
                100% { background-position: 200% 0; }
            }

            @keyframes slideIn {
                0% { left: -100%; }
                100% { left: 100%; }
            }

            /* Responsive Design */
            @media (max-width: 1200px) {
                .main-content {
                    grid-template-columns: 1fr;
                    gap: 20px;
                }
                
                .header h1 { font-size: 2.5rem; }
                .stats-grid { grid-template-columns: 1fr; }
            }

            @media (max-width: 768px) {
                .container { padding: 15px; }
                .header h1 { font-size: 2rem; }
                .header h2 { font-size: 1.2rem; }
                .btn { padding: 12px 20px; font-size: 14px; margin: 5px; }
                .violation-count { font-size: 2.5rem; }
            }

            /* Dark mode support */
            @media (prefers-color-scheme: dark) {
                .video-section, .stats-section {
                    background: rgba(30, 30, 30, 0.95);
                    color: #e0e0e0;
                }
                
                .section-title { color: #e0e0e0; }
                .status-card { background: rgba(50, 50, 50, 0.8); }
                .stat-item { background: rgba(60, 60, 60, 0.7); color: #e0e0e0; }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>Hairnet Detection System</h1>
            </div>
            
            <div class="main-content">
                <div class="video-section">
                    <h2 class="section-title">
                        <span class="icon">🎥</span>
                        Vision AI Hairnet Detection Feed
                    </h2>
                    <img id="videoFeed" src="/video_feed" alt="AI-powered hairnet detection">
                </div>
                
                <div class="stats-section">
                    <h2 class="section-title">
                        <span class="icon">📊</span>
                        System Dashboard
                    </h2>
                    
                    <div class="status-card">
                        <div class="status-dot" id="statusDot"></div>
                        <div>
                            <strong id="statusText">Connecting...</strong>
                            <div style="font-size: 0.9rem; color: #666; margin-top: 3px;" id="statusSubtext">Initializing AI models</div>
                        </div>
                    </div>
                    
                    <div class="violation-count">
                        <div style="font-size: 1.2rem; margin-bottom: 10px;">🚨 Active Violations</div>
                        <div id="violationCount">0</div>
                        <div class="violation-subtitle">Face-detected violations only</div>
                    </div>
                    
                    <div class="stats-grid">
                        <div class="stat-item">
                            <span class="stat-number" id="facesProcessed">0</span>
                            <div class="stat-label">👤 Faces Processed</div>
                        </div>
                        <div class="stat-item">
                            <span class="stat-number" id="knownEmployees">0</span>
                            <div class="stat-label">🏷️ Known Employees</div>
                        </div>
                        <div class="stat-item">
                            <span class="stat-number" id="videosRecorded">0</span>
                            <div class="stat-label">🎬 Videos Recorded</div>
                        </div>
                        <div class="stat-item">
                            <span class="stat-number" id="systemUptime">00:00</span>
                            <div class="stat-label">⏱️ System Uptime</div>
                        </div>
                    </div>
                    
                    <div class="violation-details" id="violationDetails">
                        <div style="color: #666; text-align: center;">🤖 AI system ready - Monitoring for violations...</div>
                    </div>
                </div>
            </div>
            
            <div class="controls">
                <button class="btn" onclick="startDetection()">
                    ▶️ Start AI Detection
                </button>
                <button class="btn btn-stop" onclick="stopDetection()">
                    ⏹️ Stop Detection
                </button>
            </div>
            
            <div class="footer">
                <p>🤖 Powered by YOLO AI & Face Recognition | Real-time Safety Monitoring</p>
                <p style="font-size: 0.9rem; margin-top: 10px; opacity: 0.7;">
                    Zone-focused detection • Smart face recognition • Automated video recording
                </p>
            </div>
        </div>

        <script>
            let ws = null;
            let isConnected = false;
            let reconnectAttempts = 0;
            let startTime = Date.now();
            const maxReconnectAttempts = 10;

            // Update system uptime
            function updateUptime() {
                const uptime = Math.floor((Date.now() - startTime) / 1000);
                const hours = Math.floor(uptime / 3600);
                const minutes = Math.floor((uptime % 3600) / 60);
                const seconds = uptime % 60;
                document.getElementById('systemUptime').textContent = 
                    `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
            }

            setInterval(updateUptime, 1000);

            function connectWebSocket() {
                if (reconnectAttempts >= maxReconnectAttempts) {
                    console.log('Max reconnection attempts reached');
                    updateStatus('🔴 Connection Failed', 'violation', 'Maximum retries exceeded');
                    return;
                }

                try {
                    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                    ws = new WebSocket(`${protocol}//${window.location.host}/ws`);
                    
                    ws.onopen = function(event) {
                        console.log('WebSocket connected');
                        isConnected = true;
                        reconnectAttempts = 0;
                        updateStatus('🟢 AI Detection Active', 'active', 'Real-time face-based monitoring');
                    };
                    
                    ws.onmessage = function(event) {
                        try {
                            const data = JSON.parse(event.data);
                            updateDashboard(data);
                        } catch (e) {
                            console.error('Error parsing WebSocket message:', e);
                        }
                    };
                    
                    ws.onclose = function(event) {
                        console.log('WebSocket disconnected');
                        isConnected = false;
                        updateStatus('🟡 Reconnecting...', 'inactive', 'Attempting to reconnect');
                        
                        reconnectAttempts++;
                        setTimeout(connectWebSocket, 2000 + (reconnectAttempts * 1000));
                    };
                    
                    ws.onerror = function(error) {
                        console.error('WebSocket error:', error);
                        updateStatus('🔴 Connection Error', 'violation', 'WebSocket connection failed');
                    };
                } catch (error) {
                    console.error('Failed to create WebSocket:', error);
                    updateStatus('🔴 Connection Failed', 'violation', 'Unable to establish connection');
                }
            }

            function updateDashboard(data) {
                // Update violation count with animation
                const violationCountEl = document.getElementById('violationCount');
                const currentCount = parseInt(violationCountEl.textContent);
                const newCount = data.violation_count || 0;
                
                if (newCount !== currentCount) {
                    violationCountEl.style.transform = 'scale(1.1)';
                    violationCountEl.style.color = '#ff1744';
                    setTimeout(() => {
                        violationCountEl.style.transform = 'scale(1)';
                        violationCountEl.style.color = '#f44336';
                    }, 300);
                }
                violationCountEl.textContent = newCount;
                
                // Update other stats
                document.getElementById('facesProcessed').textContent = data.violation_faces_count || 0;
                document.getElementById('knownEmployees').textContent = data.known_faces_count || 0;
                document.getElementById('videosRecorded').textContent = data.violation_videos_count || 0;
                
                // Update status and violation details
                if (data.violations && data.violations.length > 0) {
                    const faceViolations = data.violations.filter(v => v.in_zone);
                    if (faceViolations.length > 0) {
                        updateStatus('🚨 VIOLATION DETECTED!', 'violation', 'Person without hairnet in zone');
                        document.getElementById('violationDetails').innerHTML = 
                            `<div style="color: #d32f2f; font-weight: bold; background: linear-gradient(135deg, #ffebee, #fce4ec); padding: 15px; border-radius: 10px; border-left: 4px solid #f44336;">
                                ⚠️ <strong>ACTIVE VIOLATION</strong><br>
                                <small style="color: #666;">👤 ${faceViolations.length} person(s) detected without proper hairnet</small><br>
                                <small style="color: #666;">🎬 Recording violation video...</small>
                            </div>`;
                    } else {
                        updateStatus('🟢 AI Monitoring Active', 'active', 'Zone monitoring in progress');
                        document.getElementById('violationDetails').innerHTML = 
                            '<div style="color: #4caf50; text-align: center;">✅ No face-based violations detected<br><small style="color: #666;">AI monitoring compliance zone</small></div>';
                    }
                } else {
                    updateStatus('🟢 AI Monitoring Active', 'active', 'Zone monitoring in progress');
                    document.getElementById('violationDetails').innerHTML = 
                        '<div style="color: #4caf50; text-align: center;">✅ All personnel compliant<br><small style="color: #666;">Face recognition system active</small></div>';
                }

                // Update recording indicator
                if (data.recording_violation_video) {
                    document.getElementById('violationDetails').innerHTML += 
                        '<div style="margin-top: 10px; color: #ff5722; text-align: center; font-weight: bold; animation: pulse 1s infinite;">🔴 RECORDING VIOLATION VIDEO</div>';
                }
            }

            function updateStatus(text, type, subtext = '') {
                document.getElementById('statusText').textContent = text;
                document.getElementById('statusSubtext').textContent = subtext;
                const statusDot = document.getElementById('statusDot');
                statusDot.className = `status-dot status-${type}`;
            }

            // API Functions
            async function startDetection() {
                try {
                    const response = await fetch('/start-detection', { method: 'POST' });
                    const data = await response.json();
                    showNotification('✅ AI Detection Started', 'Face-based violation monitoring is now active', 'success');
                } catch (error) {
                    showNotification('❌ Error', 'Failed to start detection system', 'error');
                }
            }

            async function stopDetection() {
                try {
                    const response = await fetch('/stop-detection', { method: 'POST' });
                    const data = await response.json();
                    showNotification('🛑 Detection Stopped', 'AI monitoring has been paused', 'warning');
                } catch (error) {
                    showNotification('❌ Error', 'Failed to stop detection system', 'error');
                }
            }

            async function reloadFaces() {
                try {
                    const response = await fetch('/reload-face-database', { method: 'POST' });
                    const data = await response.json();
                    if (data.status === 'success') {
                        showNotification('🔄 Face Database Reloaded', 
                            `${data.known_faces} known employees loaded (${data.faces_added} new faces detected)`, 'success');
                    } else {
                        showNotification('❌ Reload Failed', data.message, 'error');
                    }
                } catch (error) {
                    showNotification('❌ Error', 'Failed to reload face database', 'error');
                }
            }

            async function forceReloadFaces() {
                try {
                    const response = await fetch('/force-reload-faces', { method: 'POST' });
                    const data = await response.json();
                    if (data.status === 'success') {
                        showNotification('🔥 Force Refresh Complete', 
                            `All ${data.total_faces} employee faces reprocessed from scratch`, 'success');
                    } else {
                        showNotification('❌ Force Refresh Failed', data.message, 'error');
                    }
                } catch (error) {
                    showNotification('❌ Error', 'Failed to force refresh faces', 'error');
                }
            }

            async function viewReports() {
                window.open('/reports', '_blank');
            }

            async function testSystem() {
                try {
                    const response = await fetch('/health');
                    const data = await response.json();
                    
                    let healthStatus = data.status === 'healthy' ? '✅ HEALTHY' : '⚠️ ISSUES DETECTED';
                    let message = `🔧 SYSTEM HEALTH CHECK

🎯 Overall Status: ${healthStatus}
🤖 AI Detection: ${data.detection_active ? '✅ Active' : '❌ Inactive'}
👥 Face Recognition: ${data.face_recognition_enabled ? '✅ Enabled' : '❌ Disabled'}
📹 Video Source: ${data.video_initialized ? '✅ Connected' : '❌ Disconnected'}
🌐 WebSocket Connections: ${data.websocket_connections}

📊 PERFORMANCE METRICS:
• Known Employees: ${data.known_faces_count}
• Violation Faces Saved: ${data.violation_faces_saved}
• Violation Videos: ${data.violation_videos_saved}
• Video Buffer: ${data.video_buffer_size} frames

⚙️ CONFIGURATION:
• Stream Resolution: ${data.performance_config?.stream_resolution || 'N/A'}
• Detection FPS: ${data.performance_config?.detection_fps || 'N/A'}
• Face Recognition Threshold: ${data.performance_config?.face_recognition_threshold || 'N/A'}
• RTSP URL: ${data.rtsp_url || 'N/A'}

🚀 OPTIMIZATIONS: ${Object.keys(data.optimizations || {}).length} active features`;

                    alert(message);
                } catch (error) {
                    showNotification('❌ Health Check Failed', 'Unable to retrieve system status', 'error');
                }
            }

            function showNotification(title, message, type = 'info') {
                // Create notification element
                const notification = document.createElement('div');
                notification.className = `notification notification-${type}`;
                notification.innerHTML = `
                    <div class="notification-content">
                        <strong>${title}</strong>
                        <p>${message}</p>
                    </div>
                `;
                
                // Add notification styles
                notification.style.cssText = `
                    position: fixed;
                    top: 20px;
                    right: 20px;
                    background: ${type === 'success' ? '#4caf50' : type === 'error' ? '#f44336' : type === 'warning' ? '#ff9800' : '#2196f3'};
                    color: white;
                    padding: 15px 20px;
                    border-radius: 10px;
                    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
                    z-index: 10000;
                    max-width: 350px;
                    animation: slideInRight 0.3s ease-out;
                    backdrop-filter: blur(10px);
                `;
                
                document.body.appendChild(notification);
                
                // Auto remove after 4 seconds
                setTimeout(() => {
                    notification.style.animation = 'slideOutRight 0.3s ease-in forwards';
                    setTimeout(() => notification.remove(), 300);
                }, 4000);
            }

            // CSS for notifications
            const notificationStyles = document.createElement('style');
            notificationStyles.textContent = `
                @keyframes slideInRight {
                    from { transform: translateX(100%); opacity: 0; }
                    to { transform: translateX(0); opacity: 1; }
                }
                @keyframes slideOutRight {
                    from { transform: translateX(0); opacity: 1; }
                    to { transform: translateX(100%); opacity: 0; }
                }
            `;
            document.head.appendChild(notificationStyles);

            // Initialize connections
            connectWebSocket();

            // Auto-refresh video feed to prevent stalling
            setInterval(() => {
                const video = document.getElementById('videoFeed');
                const currentSrc = video.src;
                video.src = currentSrc.split('?')[0] + '?t=' + new Date().getTime();
            }, 45000);

            // Add loading states to buttons
            function addButtonLoading(button) {
                button.disabled = true;
                button.style.opacity = '0.7';
                const originalText = button.innerHTML;
                button.innerHTML = '⏳ Processing...';
                
                setTimeout(() => {
                    button.disabled = false;
                    button.style.opacity = '1';
                    button.innerHTML = originalText;
                }, 2000);
            }

            // Add click handlers with loading states
            document.addEventListener('DOMContentLoaded', function() {
                const buttons = document.querySelectorAll('.btn');
                buttons.forEach(button => {
                    button.addEventListener('click', function() {
                        addButtonLoading(this);
                    });
                });
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/violation-logs")
async def get_violation_logs():
    """Read violation logs from CSV file and return as JSON"""
    try:
        if not detector:
            return {"violations": [], "total": 0}
        
        log_file = detector.log_file
        violations = []
        
        if log_file and log_file.exists():
            with open(log_file, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    violations.append(row)
        
        # Sort by timestamp (newest first)
        violations.sort(key=lambda x: x.get('Timestamp', ''), reverse=True)
        
        return {
            "violations": violations,
            "total": len(violations)
        }
    except Exception as e:
        logging.exception(f"Error reading violation logs: {e}")
        return {"violations": [], "total": 0}

@app.get("/violation-videos")
async def get_violation_videos():
    """Get list of saved violation video files"""
    violation_video_files = []
    if VIOLATION_VIDEO_DIR.exists():
        for video_file in VIOLATION_VIDEO_DIR.glob("*.mp4"):
            violation_video_files.append({
                "filename": video_file.name,
                "timestamp": video_file.stat().st_mtime,
                "size": video_file.stat().st_size,
                "size_mb": round(video_file.stat().st_size / (1024*1024), 2),
                "path": str(video_file)
            })
    return {"violation_videos": sorted(violation_video_files, key=lambda x: x["timestamp"], reverse=True)}

@app.get("/violation-video/{filename}")
async def get_violation_video(filename: str):
    """Get a specific violation video file"""
    file_path = VIOLATION_VIDEO_DIR / filename
    if file_path.exists() and file_path.suffix.lower() == '.mp4':
        return FileResponse(
            file_path, 
            media_type="video/mp4",
            headers={"Content-Disposition": f"inline; filename={filename}"}
        )
    raise HTTPException(status_code=404, detail="Violation video not found")

@app.get("/violation-faces")
async def get_violation_faces():
    """Get list of saved violation face images"""
    violation_face_files = []
    if VIOLATION_FACES_DIR.exists():
        for face_file in VIOLATION_FACES_DIR.glob("*.jpg"):
            violation_face_files.append({
                "filename": face_file.name,
                "timestamp": face_file.stat().st_mtime,
                "size": face_file.stat().st_size,
                "path": str(face_file)
            })
    return {"violation_faces": sorted(violation_face_files, key=lambda x: x["timestamp"], reverse=True)}

@app.get("/violation-face-image/{filename}")
async def get_violation_face_image(filename: str):
    """Get a specific violation face image"""
    file_path = VIOLATION_FACES_DIR / filename
    if file_path.exists() and file_path.suffix.lower() == '.jpg':
        return FileResponse(file_path, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Violation face image not found")

@app.get("/violation-image/{filename}")
async def get_violation_image(filename: str):
    """Get a specific violation image"""
    file_path = OUTPUT_DIR / filename
    if file_path.exists() and file_path.suffix.lower() in ['.jpg', '.png', '.jpeg']:
        return FileResponse(file_path, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Violation image not found")

@app.get("/violations-database")
async def get_violations_from_database(limit: int = 50, offset: int = 0):
    """Get violations from database with pagination"""
    connection = create_db_connection()
    if not connection:
        return {"error": "Database connection failed", "violations": [], "total": 0}
    
    try:
        with connection.cursor(pymysql.cursors.DictCursor) as cursor:
            # Get total count
            cursor.execute("SELECT COUNT(*) as total FROM violations")
            total = cursor.fetchone()['total']
            
            # Get violations with pagination
            cursor.execute("""
                SELECT id, timestamp, employee_id, employee_name, confidence, 
                       face_confidence, violation_image, violation_faces, 
                       violation_video, original_known_faces, created_at
                FROM violations 
                ORDER BY created_at DESC 
                LIMIT %s OFFSET %s
            """, (limit, offset))
            
            violations = cursor.fetchall()
            
            return {
                "violations": violations,
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": (offset + limit) < total
            }
    except Exception as e:
        logging.error(f"Error fetching violations from database: {e}")
        return {"error": str(e), "violations": [], "total": 0}
    finally:
        connection.close()

@app.get("/database-health")
async def check_database_health():
    """Check database connection and table status"""
    connection = create_db_connection()
    if not connection:
        return {"status": "error", "message": "Cannot connect to database"}
    
    try:
        with connection.cursor() as cursor:
            # Check if violations table exists
            cursor.execute("SHOW TABLES LIKE 'violations'")
            table_exists = cursor.fetchone() is not None
            
            # Get violations count
            violations_count = 0
            if table_exists:
                cursor.execute("SELECT COUNT(*) as count FROM violations")
                violations_count = cursor.fetchone()[0]
            
            return {
                "status": "healthy",
                "database_connected": True,
                "violations_table_exists": table_exists,
                "total_violations_in_db": violations_count,
                "database_config": {
                    "host": DB_CONFIG['host'],
                    "port": DB_CONFIG['port'],
                    "database": DB_CONFIG['database']
                }
            }
    except Exception as e:
        return {"status": "error", "message": str(e)}
    finally:
        connection.close()

@app.get("/face-folders-status")
async def get_face_folders_status():
    """Get detailed status of known_faces folders"""
    folders_status = []
    total_images = 0
    
    if KNOWN_FACES_DIR.exists():
        for person_folder in KNOWN_FACES_DIR.iterdir():
            if not person_folder.is_dir():
                continue
            
            folder_name = person_folder.name
            
            # Parse folder name
            try:
                parts = folder_name.split('_', 1)
                if len(parts) == 2:
                    employee_id = parts[0]
                    employee_name = parts[1].replace('_', ' ')
                else:
                    employee_id = folder_name
                    employee_name = folder_name
            except:
                employee_id = folder_name
                employee_name = folder_name
            
            # Count images
            image_files = []
            for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
                image_files.extend(list(person_folder.glob(ext)))
            
            image_count = len(image_files)
            total_images += image_count
            
            # Check if employee has embeddings
            has_embeddings = detector and employee_id in detector.known_embeddings if detector else False
            
            folders_status.append({
                "folder_name": folder_name,
                "employee_id": employee_id,
                "employee_name": employee_name,
                "image_count": image_count,
                "has_embeddings": has_embeddings,
                "folder_path": str(person_folder)
            })
    
    return {
        "folders": sorted(folders_status, key=lambda x: x["employee_id"]),
        "total_folders": len(folders_status),
        "total_images": total_images,
        "processed_employees": len(detector.known_embeddings) if detector else 0
    }

@app.get("/known-faces")
async def get_known_faces():
    """Get list of known faces in the database"""
    if detector and detector.known_embeddings:
        faces_info = []
        for emp_id, emp_name in detector.known_names.items():
            faces_info.append({
                "employee_id": emp_id,
                "employee_name": emp_name,
                "has_embedding": emp_id in detector.known_embeddings
            })
        return {"known_faces": faces_info, "total_count": len(faces_info)}
    else:
        return {"known_faces": [], "total_count": 0}

@app.get("/validation-check")
async def validation_check():
    """Enhanced endpoint to check violation counts using video count as primary metric"""
    if detector:
        violation_files_count = len(list(detector.violation_faces_dir.glob("*.jpg"))) if detector.violation_faces_dir.exists() else 0
        violation_videos_count = len(list(VIOLATION_VIDEO_DIR.glob("*.mp4"))) if VIOLATION_VIDEO_DIR.exists() else 0
        
        # Count unique employees in violations
        unique_employees = set()
        if detector.log_file and detector.log_file.exists():
            try:
                with open(detector.log_file, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        emp_id = row.get('Employee_ID')
                        if emp_id and emp_id != 'Unknown':
                            unique_employees.add(emp_id)
            except Exception as e:
                logging.error(f"Error reading log for validation: {e}")
        
        return {
            "violation_count": violation_videos_count,  # CHANGED: Use video count as primary metric
            "internal_violation_counter": detector.violation_count,  # Keep internal counter for reference
            "violation_face_save_count": detector.violation_face_save_count,
            "actual_violation_files": violation_files_count,
            "actual_violation_videos": violation_videos_count,
            "unique_employees_in_violations": len(unique_employees),
            "duplicate_prevention_active": hasattr(detector, 'current_violation_saved_faces'),
            "face_visibility_check_active": hasattr(detector, 'min_face_visibility'),
            "min_face_visibility_threshold": getattr(detector, 'min_face_visibility', 0.7) * 100,
            "video_based_counting": True,  # NEW: Indicate primary counting method
            "counts_match": violation_videos_count == detector.violation_face_save_count,  # CHANGED: Compare video count
            "files_match_counter": violation_files_count == detector.violation_face_save_count,
            "status": "synced" if violation_videos_count == detector.violation_face_save_count else "mismatched"
        }
    else:
        return {"error": "Detector not initialized"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    
    try:
        while True:
            if detector and detection_active:
                violation_videos_count = len(list(VIOLATION_VIDEO_DIR.glob("*.mp4"))) if VIOLATION_VIDEO_DIR.exists() else 0
                face_files_count = len(list(detector.violation_faces_dir.glob("*.jpg"))) if detector.violation_faces_dir.exists() else 0
                
                current_violation_faces = len(detector.current_violation_saved_faces) if hasattr(detector, 'current_violation_saved_faces') else 0
                
                # Calculate hooter timing
                hooter_elapsed = 0
                hooter_remaining = 0
                if detector.hooter_active:
                    hooter_elapsed = time.time() - detector.hooter_last_triggered
                    hooter_remaining = max(0, HOOTER_DURATION - hooter_elapsed)
                
                stats_data = {
                    "violation_count": violation_videos_count,
                    "violations": current_violations,
                    "violation_faces_count": detector.violation_face_save_count,
                    "actual_face_files": face_files_count,
                    "counts_synchronized": violation_videos_count == detector.violation_face_save_count,
                    "violation_videos_count": violation_videos_count,
                    "recording_violation_video": detector.recording_violation_video,
                    "known_faces_count": len(detector.known_embeddings) if detector.known_embeddings else 0,
                    "entry_count": detector.entry_count,
                    "current_violation_saved_faces": current_violation_faces,
                    "duplicate_prevention_active": hasattr(detector, 'current_violation_saved_faces'),
                    "face_visibility_threshold": getattr(detector, 'min_face_visibility', 0.7) * 100,
                    "timestamp": datetime.now().isoformat(),
                    "detection_active": detection_active,
                    "zone_focused": True,
                    "face_based_violations": True,
                    "performance_optimized": True,
                    "video_based_counting": True,
                    # Hooter status
                    "hooter_enabled": HOOTER_ENABLED,
                    "hooter_active": detector.hooter_active,
                    "hooter_elapsed_time": round(hooter_elapsed, 1),
                    "hooter_remaining_time": round(hooter_remaining, 1),
                    "hooter_duration": HOOTER_DURATION
                }
            else:
                stats_data = {
                    "violation_count": 0,
                    "violations": [],
                    "violation_faces_count": 0,
                    "actual_face_files": 0,
                    "counts_synchronized": True,
                    "violation_videos_count": 0,
                    "recording_violation_video": False,
                    "known_faces_count": 0,
                    "entry_count": 0,
                    "current_violation_saved_faces": 0,
                    "duplicate_prevention_active": False,
                    "face_visibility_threshold": 70,
                    "timestamp": datetime.now().isoformat(),
                    "detection_active": False,
                    "zone_focused": False,
                    "face_based_violations": False,
                    "performance_optimized": False,
                    "video_based_counting": False,
                    "hooter_enabled": HOOTER_ENABLED,
                    "hooter_active": False,
                    "hooter_elapsed_time": 0,
                    "hooter_remaining_time": 0,
                    "hooter_duration": HOOTER_DURATION
                }
            
            await websocket.send_text(json.dumps(stats_data))
            await asyncio.sleep(1)
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)

@app.post("/start-detection")
async def start_detection():
    global reader_thread, stop_event, detector, processor, cap, detection_active
    
    if not detector or not processor:
        if not initialize_detector():
            return {"status": "error", "message": "Failed to initialize optimized detector"}
    
    if not cap:
        if not initialize_video():
            return {"status": "error", "message": "Failed to initialize video source"}
    
    if reader_thread and reader_thread.is_alive():
        return {"status": "Detection already running"}
    
    # Clear stop event and start
    stop_event.clear()
    detection_active = True

    if processor:
        processor.start()
    
    # Start frame reader thread and keep reference
    reader_thread = threading.Thread(target=optimized_frame_reader, daemon=True)
    reader_thread.start()
    
    logging.info("Optimized detection started - Zone-focused processing active")
    return {"status": "Optimized detection started - Zone-focused processing active"}

@app.post("/stop-detection")
async def stop_detection():
    global detection_active, stop_event, reader_thread, cap, processor
    
    detection_active = False
    stop_event.set()
    
    # Stop processor
    if processor:
        processor.stop()
    
    # Join reader thread
    if reader_thread and reader_thread.is_alive():
        reader_thread.join(timeout=3.0)
    
    # Release capture
    if cap:
        try:
            cap.release()
        except Exception:
            pass
    
    logging.info("Optimized detection stopped")
    return {"status": "Optimized detection stopped"}

@app.get("/health")
async def health_check():
    """Enhanced health check with video-based violation counting"""
    violation_faces_count = detector.violation_face_save_count if detector else 0
    violation_videos_count = len(list(VIOLATION_VIDEO_DIR.glob("*.mp4"))) if VIOLATION_VIDEO_DIR.exists() else 0
    known_faces_count = len(detector.known_embeddings) if detector and detector.known_embeddings else 0
    
    # Check if new features are active
    duplicate_prevention_active = hasattr(detector, 'current_violation_saved_faces') if detector else False
    face_visibility_active = hasattr(detector, 'min_face_visibility') if detector else False
    min_face_visibility = getattr(detector, 'min_face_visibility', 0.5) * 100 if detector else 50
    elapsed_time = 0
    remaining_time = 0
    
    if detector and detector.hooter_active:
        elapsed_time = time.time() - detector.hooter_last_triggered
        remaining_time = max(0, HOOTER_DURATION - elapsed_time)
    
    
    return {
        "status": "healthy",
        "detection_active": detection_active,
        "detector_initialized": detector is not None,
        "video_initialized": cap is not None and cap.isOpened() if cap else False,
        "websocket_connections": len(manager.active_connections),
        "violation_faces_saved": violation_faces_count,
        "violation_videos_saved": violation_videos_count,
        "known_faces_count": known_faces_count,
        "face_recognition_enabled": detector.mtcnn is not None if detector else False,
        "face_recognition_threshold": FACE_RECOGNITION_THRESHOLD,
        "video_buffer_size": len(video_frame_buffer),
        "currently_recording_video": detector.recording_violation_video if detector else False,
        "rtsp_url": str(RTSP_URL),
        "duplicate_prevention": {
            "active": duplicate_prevention_active,
            "description": "Prevents saving multiple faces of same person per violation"
        },
        "face_visibility_check": {
            "active": face_visibility_active,
            "min_visibility_percent": min_face_visibility,
            "description": "Only recognizes faces with >50% visibility"
        },
        "optimizations": {
            "zone_focused_detection": True,
            "conditional_face_detection": True,
            "optimized_threading": True,
            "smart_frame_skipping": True,
            "reduced_detection_resolution": True,
            "violation_video_recording": True,
            "face_recognition": True,
            "duplicate_prevention": duplicate_prevention_active,
            "face_visibility_filtering": face_visibility_active
        },
        "performance_config": {
            "stream_resolution": f"{STREAM_WIDTH}x{STREAM_HEIGHT}",
            "detection_resolution": f"{DETECTION_WIDTH}x{DETECTION_HEIGHT}",
            "stream_fps": STREAM_FPS,
            "detection_fps": PROCESSING_FPS,
            "frame_skip": FRAME_SKIP,
            "video_buffer_seconds": VIDEO_BUFFER_SECONDS,
            "video_post_seconds": VIDEO_POST_SECONDS,
            "face_recognition_threshold": FACE_RECOGNITION_THRESHOLD,
            "face_visibility_threshold": min_face_visibility,
            "min_face_area_pixels": getattr(detector, 'face_area_threshold', 400) if detector else 400
        },
        "timestamp": datetime.now().isoformat(),
        "entry_tracking_disabled": True,
        "database_status": {
            "connected": create_db_connection() is not None,
            "violations_table_exists": True  # Will be verified during startup
        },
        "face_alignment": {
            "enabled": True,
            "face_input_size": f"{FACE_INPUT_SIZE}x{FACE_INPUT_SIZE}",
            "similarity_metric": "cosine_similarity",
            "alignment_method": "eye_based",
            "model": "FaceNet_InceptionResnetV1"
        },
        "violation_count": violation_videos_count,  # CHANGED: Use video count as primary metric
        "internal_violation_counter": detector.violation_count if detector else 0,  # Keep for reference
        "violation_faces_saved": violation_faces_count,
        "violation_videos_saved": violation_videos_count,
        "video_based_violation_counting": True,  # NEW: Indicate counting method
        "hooter_status": {
            "enabled": HOOTER_ENABLED,
            "active": detector.hooter_active if detector else False,
            "duration": HOOTER_DURATION,
            "elapsed_time": round(elapsed_time, 1),
            "remaining_time": round(remaining_time, 1),
            "ip": HOOTER_IP,
            "relay_number": HOOTER_RELAY,
            "last_triggered": detector.hooter_last_triggered if detector else 0
        },
    }

@app.get("/status")
async def get_status():
    return SystemStatus(
        status="active" if detection_active else "inactive",
        violations_count=len(violations_log),
        current_frame=None,
        last_violation=violations_log[-1] if violations_log else None
    )

@app.post("/optimize-performance/{detection_fps}")
async def optimize_performance(detection_fps: int):
    """Dynamically adjust detection performance"""
    global PROCESSING_FPS
    
    if detection_fps < 1:
        detection_fps = 1
    elif detection_fps > 15:
        detection_fps = 15
    
    PROCESSING_FPS = detection_fps
    
    if detector:
        detector.detection_interval = 1.0 / PROCESSING_FPS
    
    return {
        "message": f"Detection FPS optimized to {PROCESSING_FPS}",
        "detection_fps": PROCESSING_FPS,
        "stream_fps": STREAM_FPS,
        "performance_level": "High" if PROCESSING_FPS >= 10 else "Medium" if PROCESSING_FPS >= 5 else "Low"
    }

#  endpoint to get face detection statistics
@app.get("/face-detection-stats")
async def get_face_detection_stats():
    """Get detailed face detection and recognition statistics"""
    if not detector:
        return {"error": "Detector not initialized"}
    
    # Count faces by recognition status
    recognized_faces = 0
    unknown_faces = 0
    total_violations = 0
    
    if detector.log_file and detector.log_file.exists():
        try:
            with open(detector.log_file, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    total_violations += 1
                    emp_id = row.get('Employee_ID')
                    if emp_id and emp_id != 'Unknown':
                        recognized_faces += 1
                    else:
                        unknown_faces += 1
        except Exception as e:
            logging.error(f"Error reading face stats: {e}")
    
    return {
        "total_violations": total_violations,
        "recognized_faces": recognized_faces,
        "unknown_faces": unknown_faces,
        "recognition_rate": round((recognized_faces / total_violations * 100) if total_violations > 0 else 0, 2),
        "duplicate_prevention_active": hasattr(detector, 'current_violation_saved_faces'),
        "face_visibility_threshold": getattr(detector, 'min_face_visibility', 0.7) * 100,
        "min_face_area_threshold": getattr(detector, 'face_area_threshold', 400),
        "current_violation_saved_faces": len(detector.current_violation_saved_faces) if hasattr(detector, 'current_violation_saved_faces') else 0,
        "known_employees_count": len(detector.known_embeddings) if detector.known_embeddings else 0
    }

# endpoint to configure face detection parameters
@app.post("/configure-face-detection")
async def configure_face_detection(
    min_visibility: float = 0.5,
    min_face_area: int = 400,
    recognition_threshold: float = 0.8
):
    """Configure face detection and recognition parameters"""
    if not detector:
        return {"error": "Detector not initialized"}
    
    try:
        # Update face visibility threshold (0.1 to 0.9)
        if 0.1 <= min_visibility <= 0.9:
            detector.min_face_visibility = min_visibility
        
        # Update minimum face area (100 to 2000 pixels)
        if 100 <= min_face_area <= 2000:
            detector.face_area_threshold = min_face_area
        
        # Update recognition threshold (0.5 to 0.95)
        global FACE_RECOGNITION_THRESHOLD
        if 0.5 <= recognition_threshold <= 0.95:
            FACE_RECOGNITION_THRESHOLD = recognition_threshold
        
        return {
            "status": "success",
            "message": "Face detection parameters updated",
            "current_settings": {
                "min_face_visibility": detector.min_face_visibility * 100,
                "min_face_area_pixels": detector.face_area_threshold,
                "recognition_threshold": FACE_RECOGNITION_THRESHOLD
            }
        }
    except Exception as e:
        return {"status": "error", "message": f"Failed to update parameters: {e}"}

# endpoint to reset current violation state
@app.post("/reset-violation-state")
async def reset_current_violation_state():
    """Reset current violation state and clear saved faces tracker"""
    if not detector:
        return {"error": "Detector not initialized"}
    
    try:
        if hasattr(detector, 'reset_violation_state'):
            detector.reset_violation_state()
            return {
                "status": "success",
                "message": "Violation state reset successfully",
                "current_violation_saved_faces": len(detector.current_violation_saved_faces) if hasattr(detector, 'current_violation_saved_faces') else 0
            }
        else:
            return {"status": "error", "message": "Reset violation state method not available"}
    except Exception as e:
        return {"status": "error", "message": f"Failed to reset violation state: {e}"}


# Manual Hooter Control Endpoints

@app.post("/hooter/on")
async def manual_hooter_on():
    """Manually trigger hooter ON"""
    success = trigger_hooter_on()
    if success and detector:
        detector.hooter_active = True
        detector.hooter_last_triggered = time.time()
    return {
        "status": "success" if success else "failed",
        "hooter_active": detector.hooter_active if detector else False,
        "message": "Hooter turned ON manually (will not auto-off)"
    }

@app.post("/hooter/off")
async def manual_hooter_off():
    """Manually turn hooter OFF"""
    success = trigger_hooter_off()
    if success and detector:
        detector.hooter_active = False
        # Cancel auto-off timer if exists
        if detector.hooter_auto_off_timer:
            detector.hooter_auto_off_timer.cancel()
    return {
        "status": "success" if success else "failed",
        "hooter_active": detector.hooter_active if detector else False,
        "message": "Hooter turned OFF manually"
    }

@app.post("/hooter/trigger")
async def trigger_hooter_timed(duration: int = HOOTER_DURATION):
    """Trigger hooter for specified duration"""
    if duration < 1 or duration > 60:
        return {"error": "Duration must be between 1 and 60 seconds"}
    
    success = trigger_hooter_with_duration(duration)
    if success and detector:
        detector.hooter_active = True
        detector.hooter_last_triggered = time.time()
    
    return {
        "status": "success" if success else "failed",
        "hooter_active": detector.hooter_active if detector else False,
        "duration": duration,
        "message": f"Hooter will sound for {duration} seconds"
    }

@app.post("/hooter/toggle")
async def toggle_hooter_enabled(enabled: bool):
    """Enable or disable hooter functionality"""
    global HOOTER_ENABLED
    HOOTER_ENABLED = enabled
    
    # If disabling, turn off hooter if it's currently active
    if not enabled and detector and detector.hooter_active:
        trigger_hooter_off()
        detector.hooter_active = False
        if detector.hooter_auto_off_timer:
            detector.hooter_auto_off_timer.cancel()
    
    return {
        "hooter_enabled": HOOTER_ENABLED,
        "hooter_active": detector.hooter_active if detector else False
    }

@app.get("/hooter/status")
async def get_hooter_status():
    """Get current hooter status"""
    if not detector:
        return {"error": "Detector not initialized"}
    
    elapsed_time = 0
    remaining_time = 0
    
    if detector.hooter_active:
        elapsed_time = time.time() - detector.hooter_last_triggered
        remaining_time = max(0, HOOTER_DURATION - elapsed_time)
    
    return {
        "hooter_enabled": HOOTER_ENABLED,
        "hooter_active": detector.hooter_active,
        "elapsed_time": round(elapsed_time, 1),
        "remaining_time": round(remaining_time, 1),
        "duration": HOOTER_DURATION,
        "ip": HOOTER_IP,
        "relay": HOOTER_RELAY,
        "last_triggered": detector.hooter_last_triggered
    }


# ---------- STARTUP EVENT ----------
@app.on_event("startup")
async def startup_event():
    print("🚀 Optimized Hairnet Detection System v2.0 starting...")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print(f"📁 Violation faces directory: {VIOLATION_FACES_DIR}")
    print(f"🎥 Violation videos directory: {VIOLATION_VIDEO_DIR}")
    
    print(f"⚡ Performance config:")
    print(f"   - Stream resolution: {STREAM_WIDTH}x{STREAM_HEIGHT}")
    print(f"   - Detection resolution: {DETECTION_WIDTH}x{DETECTION_HEIGHT}")
    print(f"   - Stream FPS: {STREAM_FPS}")
    print(f"   - Detection FPS: {PROCESSING_FPS}")
    print(f"   - Frame skip: {FRAME_SKIP}")
    print(f"🎬 Video recording config:")
    print(f"   - Buffer duration: {VIDEO_BUFFER_SECONDS} seconds before violation")
    print(f"   - Post violation: {VIDEO_POST_SECONDS} seconds after violation")
    print(f"   - Video recording FPS: {VIDEO_BUFFER_FPS}")
    
    # Initialize detector (will automatically check for new faces)
    print("🔍 Initializing detector and checking for new known faces...")
    if initialize_detector():
        print("✅ Optimized detector initialized successfully")
        if detector:
            print(f"👥 Face recognition ready with {len(detector.known_embeddings)} known employees")
    else:
        print("❌ Failed to initialize detector")
        return
    
    # Initialize database
    print("🗄️ Initializing database connection...")
    if create_violations_table():
        print("✅ Database initialized successfully")
        
        # Test database health
        connection = create_db_connection()
        if connection:
            connection.close()
            print("✅ Database connection verified")
        else:
            print("⚠️ Database connection failed - violations will only be saved to CSV")
    else:
        print("⚠️ Database setup failed - violations will only be saved to CSV")

    # Initialize video
    if initialize_video():
        print("✅ Video source initialized with optimized settings")
    else:
        print("❌ Failed to initialize video source")
        return
    
    print("🎯 Zone-focused detection: Only processing compliance zone area")
    print("🔍 Smart face detection: Only during actual violations")
    print("👥 Face recognition: Automatic new face detection on startup")
    print("🌐 Access the web interface at: http://localhost:5043")
    print("⚡ Optimizations active - Reduced latency and improved performance!")
    print("🆕 NEW: Application automatically checks for new known faces on every startup!")

# ---------- SHUTDOWN EVENT ----------
@app.on_event("shutdown")
async def shutdown_event():
    global detection_active, cap
    detection_active = False
    stop_event.set()
    
    # Turn off hooter if active
    if detector and detector.hooter_active:
        trigger_hooter_off()
        if detector.hooter_auto_off_timer:
            detector.hooter_auto_off_timer.cancel()
    
    if processor:
        processor.stop()
    
    if cap:
        cap.release()
    
    print("🛑 Optimized Hairnet Detection System stopped!")

if __name__ == '__main__':
    uvicorn.run("appv20hooterV2:app", host='0.0.0.0', port=4053, reload=True)
