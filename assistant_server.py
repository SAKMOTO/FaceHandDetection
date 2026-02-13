# ---------------------- CLIENT CODE (camera_gesture_client.py) ----------------------
import cv2
import mediapipe as mp
import numpy as np
import requests
import time
import threading
import speech_recognition as sr
from queue import Queue
import sys
import os
import json

# COMPLETELY SILENCE ALL WARNINGS
os.environ['GLOG_minloglevel'] = '3'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings("ignore")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

print("🚀 Initializing camera and models...")

# Initialize models with optimized settings
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.5,
    model_complexity=1
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

face_detection = mp_face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.7
)

# Server URL
SERVER_URL = "http://127.0.0.1:8000"

# State variables
listening = False
last_gesture_time = 0
GESTURE_COOLDOWN = 2.0
last_emotion_time = 0
EMOTION_COOLDOWN = 3.0

# Gesture types
GESTURE_NONE = 0
GESTURE_PALM_OPEN = 1
GESTURE_THUMBS_UP = 2
GESTURE_PEACE = 3
GESTURE_FIST = 4
GESTURE_OK = 5
GESTURE_ROCK = 6
GESTURE_HEART = 7
GESTURE_CALL = 8

# Emotion types
EMOTION_NEUTRAL = 0
EMOTION_HAPPY = 1
EMOTION_SAD = 2
EMOTION_SURPRISED = 3
EMOTION_ANGRY = 4

def check_server_status():
    try:
        response = requests.get(f"{SERVER_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        print("❌ Server not found. Running in camera-only mode.")
        return False

def send_to_server(endpoint, data):
    try:
        response = requests.post(f"{SERVER_URL}/{endpoint}", json=data, timeout=5)
        return response.json()
    except:
        return {"status": "error", "message": "Server unavailable"}

def detect_emotion(face_landmarks):
    """Detect basic emotions from facial landmarks"""
    if not face_landmarks:
        return EMOTION_NEUTRAL
    
    landmarks = face_landmarks.landmark
    
    # Key points for emotion detection
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose_tip = landmarks[4]
    mouth_left = landmarks[61]
    mouth_right = landmarks[291]
    mouth_top = landmarks[13]
    mouth_bottom = landmarks[14]
    
    # Calculate distances for emotion detection
    eye_distance = abs(left_eye.y - right_eye.y)
    mouth_height = abs(mouth_top.y - mouth_bottom.y)
    mouth_width = abs(mouth_left.x - mouth_right.x)
    
    # Simple emotion detection logic
    if mouth_height > 0.05:  # Big open mouth
        return EMOTION_SURPRISED
    elif mouth_width < 0.15 and mouth_height < 0.02:  # Small tight mouth
        return EMOTION_ANGRY
    elif mouth_width > 0.2 and mouth_height > 0.03:  # Wide smile
        return EMOTION_HAPPY
    elif eye_distance > 0.02 and mouth_height < 0.02:  # Droopy eyes, small mouth
        return EMOTION_SAD
    
    return EMOTION_NEUTRAL

def detect_advanced_gesture(hand_landmarks):
    """Advanced gesture detection with more gestures"""
    landmarks = hand_landmarks.landmark
    
    # Get key points
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    index_tip = landmarks[8]
    index_pip = landmarks[6]
    index_mcp = landmarks[5]
    middle_tip = landmarks[12]
    middle_pip = landmarks[10]
    middle_mcp = landmarks[9]
    ring_tip = landmarks[16]
    ring_pip = landmarks[14]
    ring_mcp = landmarks[13]
    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]
    pinky_mcp = landmarks[17]
    wrist = landmarks[0]

    # Check finger states
    fingers = []
    
    # Thumb (different logic due to different axis)
    fingers.append(thumb_tip.x < thumb_ip.x if thumb_tip.x < wrist.x else thumb_tip.x > thumb_ip.x)
    
    # Other fingers
    fingers.append(index_tip.y < index_pip.y)
    fingers.append(middle_tip.y < middle_pip.y)
    fingers.append(ring_tip.y < ring_pip.y)
    fingers.append(pinky_tip.y < pinky_pip.y)

    # Advanced gesture detection
    # OK gesture (thumb and index finger touching)
    thumb_index_distance = np.sqrt((thumb_tip.x - index_tip.x)**2 + (thumb_tip.y - index_tip.y)**2)
    if thumb_index_distance < 0.05 and not any(fingers[2:]):
        return GESTURE_OK
    
    # Rock gesture (index and pinky extended, others closed)
    if fingers[1] and fingers[4] and not fingers[2] and not fingers[3]:
        return GESTURE_ROCK
    
    # Heart gesture (both thumbs and index fingers forming heart shape)
    # This would need two hands, so we'll keep it simple
    
    # Call gesture (thumb and pinky extended, others closed)
    if fingers[0] and fingers[4] and not any(fingers[1:4]):
        return GESTURE_CALL
    
    # Basic gestures
    if all(fingers):
        return GESTURE_PALM_OPEN
    elif fingers[0] and not any(fingers[1:]):
        return GESTURE_THUMBS_UP
    elif fingers[1] and fingers[2] and not any(fingers[3:]):
        return GESTURE_PEACE
    elif not any(fingers):
        return GESTURE_FIST
    
    return GESTURE_NONE

def main():
    global listening, last_gesture_time, last_emotion_time

    print("📷 Opening camera...")
    
    # Try multiple camera indices
    for camera_index in [0, 1, 2]:
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            print(f"✅ Camera found at index {camera_index}")
            break
        else:
            print(f"❌ Camera index {camera_index} not available")
            cap = None
    
    if cap is None or not cap.isOpened():
        print("❌ ERROR: No camera found! Check your webcam connection.")
        return

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("✅ Camera initialized successfully!")
    print("👋 Show your hands and face to the camera")
    print("🎯 Gestures: Open Palm | Thumbs Up | Peace | Fist | OK | Rock | Call")
    print("😊 Emotions: Happy | Sad | Surprised | Angry | Neutral")
    print("⏹️  Press 'Q' to quit")

    server_available = check_server_status()

    try:
        while True:
            # Read frame
            success, frame = cap.read()
            if not success:
                print("❌ Failed to read frame")
                break

            # Flip and convert
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            current_gesture = GESTURE_NONE
            current_emotion = EMOTION_NEUTRAL
            hand_detected = False
            face_detected = False
            face_landmarks_for_emotion = None

            # Process hands
            hand_results = hands.process(rgb_frame)
            if hand_results.multi_hand_landmarks:
                hand_detected = True
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    gesture = detect_advanced_gesture(hand_landmarks)
                    if gesture != GESTURE_NONE:
                        current_gesture = gesture

            # Process faces for emotion detection
            face_results = face_mesh.process(rgb_frame)
            if face_results.multi_face_landmarks:
                face_detected = True
                for face_landmarks in face_results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, face_landmarks, mp_face_mesh.FACEMESH_TESSELATION,
                        None,
                        mp_drawing_styles.get_default_face_mesh_tesselation_style()
                    )
                    face_landmarks_for_emotion = face_landmarks
                    
                    # Detect emotion
                    emotion = detect_emotion(face_landmarks)
                    if emotion != EMOTION_NEUTRAL:
                        current_emotion = emotion

            # Display detection status
            status_text = []
            if hand_detected:
                status_text.append("✋ Hand Detected")
            if face_detected:
                status_text.append("😊 Face Detected")
            
            if status_text:
                cv2.putText(frame, " | ".join(status_text), (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Display gesture info
            gesture_names = {
                GESTURE_PALM_OPEN: "Open Palm",
                GESTURE_THUMBS_UP: "Thumbs Up", 
                GESTURE_PEACE: "Peace Sign",
                GESTURE_FIST: "Fist",
                GESTURE_OK: "OK Sign",
                GESTURE_ROCK: "Rock Sign",
                GESTURE_CALL: "Call Me"
            }
            
            if current_gesture != GESTURE_NONE:
                gesture_name = gesture_names.get(current_gesture, "Unknown")
                cv2.putText(frame, f"Gesture: {gesture_name}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                
                # Send gesture to server with cooldown
                current_time = time.time()
                if current_time - last_gesture_time > GESTURE_COOLDOWN:
                    if server_available:
                        send_to_server("gesture", {"gesture": gesture_name})
                    last_gesture_time = current_time

            # Display emotion info
            emotion_names = {
                EMOTION_NEUTRAL: "Neutral",
                EMOTION_HAPPY: "Happy",
                EMOTION_SAD: "Sad",
                EMOTION_SURPRISED: "Surprised",
                EMOTION_ANGRY: "Angry"
            }
            
            if current_emotion != EMOTION_NEUTRAL:
                emotion_name = emotion_names.get(current_emotion, "Unknown")
                cv2.putText(frame, f"Emotion: {emotion_name}", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Send emotion to server with cooldown
                current_time = time.time()
                if current_time - last_emotion_time > EMOTION_COOLDOWN:
                    if server_available:
                        send_to_server("emotion", {"emotion": emotion_name})
                    last_emotion_time = current_time

            # Display server status
            server_status = "Server: ✅ Online" if server_available else "Server: ❌ Offline"
            cv2.putText(frame, server_status, (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # Display instructions
            cv2.putText(frame, "Press 'Q' to quit", (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # Show frame
            cv2.imshow('AI Assistant - Advanced Gesture & Emotion Detection', frame)

            # Exit on Q key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Application closed")

if __name__ == "__main__":
    main()