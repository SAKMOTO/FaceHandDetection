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

# COMPLETELY SILENCE ALL WARNINGS
os.environ['GLOG_minloglevel'] = '3'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings("ignore")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

print("🚀 Initializing camera and models...")

# Initialize models with SIMPLE settings
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Server URL
SERVER_URL = "http://127.0.0.1:8000"

# State variables
listening = False
last_gesture_time = 0
GESTURE_COOLDOWN = 2.0

# Gesture types
GESTURE_NONE = 0
GESTURE_PALM_OPEN = 1
GESTURE_THUMBS_UP = 2
GESTURE_PEACE = 3
GESTURE_FIST = 4

def check_server_status():
    try:
        response = requests.get(f"{SERVER_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        print("❌ Server not found. Running in camera-only mode.")
        return False

def detect_gesture(hand_landmarks):
    landmarks = hand_landmarks.landmark
    
    # Get key points
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    index_tip = landmarks[8]
    index_pip = landmarks[6]
    middle_tip = landmarks[12]
    middle_pip = landmarks[10]
    ring_tip = landmarks[16]
    ring_pip = landmarks[14]
    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]

    # Check finger states
    fingers = []
    
    # Thumb
    fingers.append(thumb_tip.x < thumb_ip.x)
    
    # Other fingers
    fingers.append(index_tip.y < index_pip.y)
    fingers.append(middle_tip.y < middle_pip.y)
    fingers.append(ring_tip.y < ring_pip.y)
    fingers.append(pinky_tip.y < pinky_pip.y)

    # Gesture detection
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
    global listening, last_gesture_time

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
    print("🎯 Gestures: Open Palm | Thumbs Up | Peace | Fist")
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
            hand_detected = False
            face_detected = False

            # Process hands
            hand_results = hands.process(rgb_frame)
            if hand_results.multi_hand_landmarks:
                hand_detected = True
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                        mp.solutions.drawing_styles.get_default_hand_connections_style()
                    )
                    
                    gesture = detect_gesture(hand_landmarks)
                    if gesture != GESTURE_NONE:
                        current_gesture = gesture

            # Process faces
            face_results = face_mesh.process(rgb_frame)
            if face_results.multi_face_landmarks:
                face_detected = True
                for face_landmarks in face_results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, face_landmarks, mp_face_mesh.FACEMESH_TESSELATION,
                        None,
                        mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
                    )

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
                GESTURE_FIST: "Fist"
            }
            
            if current_gesture != GESTURE_NONE:
                cv2.putText(frame, f"Gesture: {gesture_names.get(current_gesture, 'Unknown')}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            # Display server status
            server_status = "Server: ✅ Online" if server_available else "Server: ❌ Offline"
            cv2.putText(frame, server_status, (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # Display instructions
            cv2.putText(frame, "Press 'Q' to quit", (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # Show frame
            cv2.imshow('AI Assistant - Face & Hand Detection', frame)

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