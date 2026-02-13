import cv2
import time
import numpy as np
import mediapipe as mp
import subprocess
import os
import speech_recognition as sr
import pyttsx3
import google.generativeai as genai
import threading
from queue import Queue
import requests
import json
import re

# Initialize MediaPipe solutions
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize models
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=2,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

hands = mp_hands.Hands(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# 🔑 Set your Google Gemini API key
GOOGLE_API_KEY = "AIzaSyDOhRmTo7ycJ-cUaDf2SyBHbcZHGvYtCqg"
genai.configure(api_key=GOOGLE_API_KEY)

# Initialize TTS engine
engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

# Queue for communication between threads
voice_command_queue = Queue()
assistant_response_queue = Queue()

# VTube Studio API configuration
VTS_API_URL = "http://127.0.0.1:8001"
VTS_API_TOKEN = None  # Will be set after authentication

# Function to check if VTube Studio is running
def is_vtube_studio_running():
    try:
        response = requests.get(f"{VTS_API_URL}/api", timeout=2)
        return response.status_code == 200
    except:
        return False

# Function to authenticate with VTube Studio API
def authenticate_vts():
    global VTS_API_TOKEN
    try:
        # First check if VTS is running
        if not is_vtube_studio_running():
            print("VTube Studio is not running. Please start it first.")
            return False
            
        # Request authentication token
        auth_payload = {
            "pluginName": "AI Assistant VTuber",
            "pluginDeveloper": "Your Name",
            "authenticationToken": ""  # Leave empty for first-time auth
        }
        
        response = requests.post(f"{VTS_API_URL}/api/tokens", json=auth_payload, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data["messageType"] == "AuthenticationTokenResponse":
                VTS_API_TOKEN = data["data"]["authenticationToken"]
                print("VTube Studio authentication token received")
                print("Please accept the permission request in VTube Studio")
                
                # Wait a moment for user to accept the request
                time.sleep(5)
                
                # Now try to authenticate with the token
                auth_payload = {
                    "pluginName": "AI Assistant VTuber",
                    "pluginDeveloper": "Your Name",
                    "authenticationToken": VTS_API_TOKEN
                }
                
                response = requests.post(f"{VTS_API_URL}/api/authenticate", json=auth_payload, timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    if data["messageType"] == "AuthenticationResponse" and data["data"]["authenticated"]:
                        print("Successfully authenticated with VTube Studio API")
                        return True
                    else:
                        print("Authentication failed. Please check VTube Studio.")
                        # Try to manually check for pending requests
                        print("Please check VTube Studio's 'Plugin Security' tab for pending requests")
                else:
                    print("Failed to connect to VTube Studio API")
        else:
            print("Could not get authentication token. Is VTube Studio running?")
        return False
    except Exception as e:
        print(f"Error authenticating with VTube Studio: {e}")
        return False

# Function to send mouth movement data to VTube Studio
def send_mouth_data(mouth_open_value):
    if not VTS_API_TOKEN:
        return False
    
    try:
        # Create injection request for mouth opening
        injection_payload = {
            "data": {
                "id": "mouthOpen",
                "value": mouth_open_value,
                "weight": 1.0
            }
        }
        
        response = requests.post(f"{VTS_API_URL}/api/plugin/injection/request", 
                                json=injection_payload, timeout=2)
        return response.status_code == 200
    except Exception as e:
        print(f"Error sending mouth data to VTube Studio: {e}")
        return False

# Function to control macOS volume
def set_mac_volume(change_type):
    """
    change_type: 'up', 'down', or 'mute'
    """
    try:
        if change_type == 'up':
            # Increase volume by 10%
            os.system("osascript -e 'set volume output volume (output volume of (get volume settings) + 10)'")
        elif change_type == 'down':
            # Decrease volume by 10%
            os.system("osascript -e 'set volume output volume (output volume of (get volume settings) - 10)'")
        elif change_type == 'mute':
            # Toggle mute
            os.system("osascript -e 'set volume with output muted'")
    except Exception as e:
        print(f"Error controlling volume: {e}")

# Function to control macOS media playback
def control_media(action):
    """
    action: 'playpause', 'next', 'previous'
    """
    try:
        if action == 'playpause':
            os.system("osascript -e 'tell application \"System Events\" to key code 49'")
        elif action == 'next':
            os.system("osascript -e 'tell application \"System Events\" to key code 124'")
        elif action == 'previous':
            os.system("osascript -e 'tell application \"System Events\" to key code 123'")
    except Exception as e:
        print(f"Error controlling media: {e}")

# Function to estimate age based on facial features
def estimate_age(face_landmarks, image_shape, face_width):
    if face_landmarks is None:
        return "Unknown"
    
    h, w = image_shape[:2]
    
    try:
        # Get key facial landmarks
        forehead_y = face_landmarks.landmark[10].y * h
        chin_y = face_landmarks.landmark[152].y * h
        left_eye_outer_x = face_landmarks.landmark[33].x * w
        right_eye_outer_x = face_landmarks.landmark[263].x * w
        nose_tip_y = face_landmarks.landmark[1].y * h
        
        # Calculate face proportions
        face_height = abs(chin_y - forehead_y)
        face_width = abs(right_eye_outer_x - left_eye_outer_x)
        
        # Calculate ratios
        face_ratio = face_height / face_width if face_width > 0 else 0
        eye_position_ratio = (nose_tip_y - forehead_y) / (chin_y - forehead_y) if (chin_y - forehead_y) > 0 else 0
        
        if face_width > 180:
            if face_ratio > 1.5:
                return "45-60"
            elif face_ratio > 1.3:
                return "30-45"
            else:
                if eye_position_ratio > 0.35:
                    return "25-35"
                else:
                    return "18-30"
        elif face_width > 140:
            if face_ratio > 1.4:
                return "45-60"
            elif face_ratio > 1.25:
                return "30-45"
            else:
                if eye_position_ratio > 0.4:
                    return "25-35"
                else:
                    return "18-25"
        elif face_width > 100:
            if eye_position_ratio > 0.45:
                return "13-18"
            else:
                return "18-25"
        else:
            if eye_position_ratio > 0.5:
                return "0-12"
            else:
                return "13-18"
            
    except Exception as e:
        print(f"Error in age estimation: {e}")
        return "Unknown"

# Function to estimate gender based on facial features
def estimate_gender(face_landmarks, image_shape):
    if face_landmarks is None:
        return "Unknown"
    
    h, w = image_shape[:2]
    
    try:
        # Key facial landmarks
        jaw_left = face_landmarks.landmark[234]
        jaw_right = face_landmarks.landmark[454]
        cheek_left = face_landmarks.landmark[50]
        cheek_right = face_landmarks.landmark[280]
        brow_left = face_landmarks.landmark[46]
        brow_right = face_landmarks.landmark[276]
        
        # Measurements
        jaw_width = abs(jaw_right.x - jaw_left.x) * w
        cheek_width = abs(cheek_right.x - cheek_left.x) * w
        brow_width = abs(brow_right.x - brow_left.x) * w
        forehead = face_landmarks.landmark[10]
        chin = face_landmarks.landmark[152]
        face_height = abs(chin.y - forehead.y) * h
        
        # Ratios
        jaw_to_face_ratio = jaw_width / face_height if face_height > 0 else 0
        cheek_to_jaw_ratio = cheek_width / jaw_width if jaw_width > 0 else 0
        brow_to_jaw_ratio = brow_width / jaw_width if jaw_width > 0 else 0
        
        gender_score = 0
        if jaw_to_face_ratio > 0.65:
            gender_score += 2
        elif jaw_to_face_ratio > 0.6:
            gender_score += 1
        if cheek_to_jaw_ratio < 0.9:
            gender_score += 1
        if brow_to_jaw_ratio > 0.85:
            gender_score += 1
        
        if gender_score >= 3:
            return "Male"
        elif gender_score <= 1:
            return "Female"
        else:
            return "Unknown"
            
    except Exception as e:
        print(f"Error in gender estimation: {e}")
        return "Unknown"

def speak(text):
    """Convert text to speech with lip sync for VTube Studio"""
    # Clean up text for better TTS
    clean_text = re.sub(r'[^\w\s.,!?;:]', '', text)
    
    # Start lip sync thread if VTube Studio is connected
    if VTS_API_TOKEN:
        lip_sync_thread = threading.Thread(target=lip_sync_animation, args=(clean_text,))
        lip_sync_thread.daemon = True
        lip_sync_thread.start()
    
    # Speak the text
    engine.say(clean_text)
    engine.runAndWait()
    
    # Stop mouth movement after speaking if VTube Studio is connected
    if VTS_API_TOKEN:
        send_mouth_data(0)

def lip_sync_animation(text):
    """Animate mouth based on speech text for VTube Studio"""
    words = text.split()
    for word in words:
        # Calculate mouth openness based on vowel content
        vowel_count = sum(1 for char in word if char.lower() in 'aeiou')
        mouth_openness = min(1.0, vowel_count / max(1, len(word)) * 2)
        
        # Send mouth data to VTube Studio
        send_mouth_data(mouth_openness)
        
        # Wait based on word length
        time.sleep(len(word) * 0.05)
        
        # Close mouth slightly between words
        send_mouth_data(mouth_openness * 0.3)
        time.sleep(0.05)

def recognize_speech():
    """Capture voice and convert to text - runs in a separate thread"""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\nListening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=3, phrase_time_limit=5)
            
            try:
                text = recognizer.recognize_google(audio).lower()
                print("You said:", text)
                return text
            except sr.UnknownValueError:
                print("Sorry, I could not understand.")
                return ""
            except sr.RequestError:
                print("Speech recognition service error.")
                return ""
        except sr.WaitTimeoutError:
            print("Listening timed out.")
            return ""

def ask_gemini(prompt):
    """Send query to Gemini and return response"""
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")  # you can use gemini-1.5-pro also
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Sorry, I had an issue answering that. Error: {str(e)}"

def voice_listener_thread():
    """Thread for handling voice listening"""
    while True:
        if not voice_command_queue.empty():
            command = voice_command_queue.get()
            if command == "LISTEN":
                query = recognize_speech()
                if query:
                    if "bye" in query or "exit" in query or "quit" in query:
                        assistant_response_queue.put("Goodbye! Have a great day.")
                        break
                    else:
                        # Get AI response
                        answer = ask_gemini(query)
                        print("AI Assistant:", answer)
                        assistant_response_queue.put(answer)
            elif command == "EXIT":
                break
        time.sleep(0.1)  # Prevent busy waiting

# Improved gesture detection functions
def is_thumbs_up(hand_landmarks, h, w):
    """Check if hand is showing thumbs up gesture"""
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]
    
    # Thumb is extended (tip is higher than IP joint)
    thumb_extended = thumb_tip.y < thumb_ip.y
    
    # Other fingers are closed (tips are lower than PIP joints)
    index_closed = index_tip.y > index_pip.y
    middle_closed = middle_tip.y > hand_landmarks.landmark[10].y
    ring_closed = ring_tip.y > hand_landmarks.landmark[14].y
    pinky_closed = pinky_tip.y > hand_landmarks.landmark[18].y
    
    return thumb_extended and index_closed and middle_closed and ring_closed and pinky_closed

def is_thumbs_down(hand_landmarks, h, w):
    """Check if hand is showing thumbs down gesture"""
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]
    
    # Thumb is pointing down (tip is lower than IP joint)
    thumb_down = thumb_tip.y > thumb_ip.y
    
    # Other fingers are closed (tips are lower than PIP joints)
    index_closed = index_tip.y > index_pip.y
    middle_closed = middle_tip.y > hand_landmarks.landmark[10].y
    ring_closed = ring_tip.y > hand_landmarks.landmark[14].y
    pinky_closed = pinky_tip.y > hand_landmarks.landmark[18].y
    
    return thumb_down and index_closed and middle_closed and ring_closed and pinky_closed

def is_peace_sign(hand_landmarks, h, w):
    """Check if hand is showing peace sign (V sign)"""
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    middle_tip = hand_landmarks.landmark[12]
    middle_pip = hand_landmarks.landmark[10]
    ring_tip = hand_landmarks.landmark[16]
    ring_pip = hand_landmarks.landmark[14]
    pinky_tip = hand_landmarks.landmark[20]
    pinky_pip = hand_landmarks.landmark[18]
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    
    # Index and middle fingers are extended
    index_extended = index_tip.y < index_pip.y
    middle_extended = middle_tip.y < middle_pip.y
    
    # Ring and pinky fingers are closed
    ring_closed = ring_tip.y > ring_pip.y
    pinky_closed = pinky_tip.y > pinky_pip.y
    
    # Thumb is closed
    thumb_closed = thumb_tip.y > thumb_ip.y
    
    return index_extended and middle_extended and ring_closed and pinky_closed and thumb_closed

def is_ok_sign(hand_landmarks, h, w):
    """Check if hand is showing OK sign"""
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]
    
    # Thumb and index finger tips are close together (forming a circle)
    thumb_index_distance = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5
    thumb_index_touching = thumb_index_distance < 0.05  # Adjust threshold as needed
    
    # Other fingers are extended
    middle_extended = middle_tip.y < hand_landmarks.landmark[9].y
    ring_extended = ring_tip.y < hand_landmarks.landmark[13].y
    pinky_extended = pinky_tip.y < hand_landmarks.landmark[17].y
    
    return thumb_index_touching and middle_extended and ring_extended and pinky_extended

def is_fist(hand_landmarks, h, w):
    """Check if hand is making a fist"""
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    middle_tip = hand_landmarks.landmark[12]
    middle_pip = hand_landmarks.landmark[10]
    ring_tip = hand_landmarks.landmark[16]
    ring_pip = hand_landmarks.landmark[14]
    pinky_tip = hand_landmarks.landmark[20]
    pinky_pip = hand_landmarks.landmark[18]
    
    # All fingers are closed (tips are lower than PIP joints)
    thumb_closed = thumb_tip.y > thumb_ip.y
    index_closed = index_tip.y > index_pip.y
    middle_closed = middle_tip.y > middle_pip.y
    ring_closed = ring_tip.y > ring_pip.y
    pinky_closed = pinky_tip.y > pinky_pip.y
    
    return thumb_closed and index_closed and middle_closed and ring_closed and pinky_closed

def is_open_palm(hand_landmarks, h, w):
    """Check if hand is showing open palm"""
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    middle_tip = hand_landmarks.landmark[12]
    middle_pip = hand_landmarks.landmark[10]
    ring_tip = hand_landmarks.landmark[16]
    ring_pip = hand_landmarks.landmark[14]
    pinky_tip = hand_landmarks.landmark[20]
    pinky_pip = hand_landmarks.landmark[18]
    
    # All fingers are extended (tips are higher than PIP joints)
    thumb_extended = thumb_tip.y < thumb_ip.y
    index_extended = index_tip.y < index_pip.y
    middle_extended = middle_tip.y < middle_pip.y
    ring_extended = ring_tip.y < ring_pip.y
    pinky_extended = pinky_tip.y < pinky_pip.y
    
    return thumb_extended and index_extended and middle_extended and ring_extended and pinky_extended

# Initialize video capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera")
    exit(1)

prev_time = 0
curr_time = 0
last_gesture_time = 0
gesture_cooldown = 1.0  # seconds between gesture actions

# Voice command activation state
listening_for_command = False
last_listening_state_change = 0
listening_cooldown = 2.0  # seconds between listening state changes

# Try to authenticate with VTube Studio
print("Attempting to connect to VTube Studio...")
vts_connected = authenticate_vts()
if not vts_connected:
    print("VTube Studio not found or connection failed. Lip sync will not work.")
    print("Please make sure VTube Studio is running and the API is enabled in settings.")
    print("1. Open VTube Studio")
    print("2. Go to Settings → API")
    print("3. Enable 'Plugin API' and 'Allow Unauthenticated Plugins'")
    print("4. Check the 'Plugin Security' tab for pending requests")
    print("5. Try running the script again")

# Start the voice listener thread
listener_thread = threading.Thread(target=voice_listener_thread, daemon=True)
listener_thread.start()

print("Starting video capture. Press 'q' to quit.")
print("Gesture Controls:")
print("- Thumbs Up: Volume Up")
print("- Thumbs Down: Volume Down")
print("- Peace Sign (V): Play/Pause")
print("- OK Sign: Next Track")
print("- Fist: Previous Track")
print("- Open Palm: Activate Voice Command")
print("Say 'bye' or 'exit' to quit the voice assistant.")

# Manual authentication retry option
def try_manual_authentication():
    global vts_connected, VTS_API_TOKEN
    print("\nAttempting manual authentication...")
    vts_connected = authenticate_vts()
    return vts_connected

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    
    face_detection_results = face_detection.process(image_rgb)
    face_mesh_results = face_mesh.process(image_rgb)
    hands_results = hands.process(image_rgb)
    
    image_rgb.flags.writeable = True
    frame = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    
    # Face detection + Age/Gender
    if face_detection_results.detections:
        for detection in face_detection_results.detections:
            mp_drawing.draw_detection(frame, detection)
            bbox = detection.location_data.relative_bounding_box
            h, w, c = frame.shape
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            
            age = "Unknown"
            gender = "Unknown"
            
            if face_mesh_results.multi_face_landmarks:
                face_landmarks = face_mesh_results.multi_face_landmarks[0]
                age = estimate_age(face_landmarks, frame.shape, width)
                gender = estimate_gender(face_landmarks, frame.shape)
            
            label = f"{gender}, {age}"
            cv2.putText(frame, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    
    # Face mesh drawing
    if face_mesh_results.multi_face_landmarks:
        for face_landmarks in face_mesh_results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
    
    # Hand landmarks + Gesture control
    current_time = time.time()
    if hands_results.multi_hand_landmarks:
        for hand_landmarks in hands_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())
            
            # Get hand landmarks
            h, w, _ = frame.shape
            
            # Check if enough time has passed since last gesture
            if current_time - last_gesture_time > gesture_cooldown:
                
                # Thumbs Up (Volume Up)
                if is_thumbs_up(hand_landmarks, h, w):
                    cv2.putText(frame, "Gesture: Thumbs Up (Volume Up)", (50, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                    set_mac_volume('up')
                    last_gesture_time = current_time
                    print("Volume Increased")
                
                # Thumbs Down (Volume Down)
                elif is_thumbs_down(hand_landmarks, h, w):
                    cv2.putText(frame, "Gesture: Thumbs Down (Volume Down)", (50, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
                    set_mac_volume('down')
                    last_gesture_time = current_time
                    print("Volume Decreased")
                
                # Peace Sign/V Sign (Play/Pause)
                elif is_peace_sign(hand_landmarks, h, w):
                    cv2.putText(frame, "Gesture: Peace Sign (Play/Pause)", (50, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
                    control_media('playpause')
                    last_gesture_time = current_time
                    print("Play/Pause Toggled")
                
                # OK Sign (Next Track)
                elif is_ok_sign(hand_landmarks, h, w):
                    cv2.putText(frame, "Gesture: OK Sign (Next Track)", (50, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2, cv2.LINE_AA)
                    control_media('next')
                    last_gesture_time = current_time
                    print("Next Track")
                
                # Fist (Previous Track)
                elif is_fist(hand_landmarks, h, w):
                    cv2.putText(frame, "Gesture: Fist (Previous Track)", (50, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                    control_media('previous')
                    last_gesture_time = current_time
                    print("Previous Track")
                
                # Open Palm (Activate Voice Command)
                elif is_open_palm(hand_landmarks, h, w):
                    if current_time - last_listening_state_change > listening_cooldown:
                        listening_for_command = True
                        last_listening_state_change = current_time
                        cv2.putText(frame, "Voice Command: ON", (50, 280),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                        print("Voice command ON")
                        # Send command to listener thread
                        voice_command_queue.put("LISTEN")
                        last_gesture_time = current_time
    
    # Check for assistant responses
    if not assistant_response_queue.empty():
        response = assistant_response_queue.get()
        speak(response)
        if "goodbye" in response.lower():
            break
    
    # FPS display
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Display gesture cooldown status
    cooldown_remaining = max(0, gesture_cooldown - (current_time - last_gesture_time))
    cv2.putText(frame, f"Gesture Cooldown: {cooldown_remaining:.1f}s", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Voice command status
    status = "ON" if listening_for_command else "OFF"
    cv2.putText(frame, f"Voice Command: {status}", (10, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # VTube Studio connection status
    vts_status = "Connected" if vts_connected else "Disconnected"
    vts_color = (0, 255, 0) if vts_connected else (0, 0, 255)
    cv2.putText(frame, f"VTube Studio: {vts_status}", (10, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, vts_color, 1)
    
    # Instructions
    cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Manual authentication retry button
    if not vts_connected:
        cv2.putText(frame, "Press 'r' to retry VTube Studio connection", (10, 150), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    cv2.imshow('Face, Hand Landmarks, Age/Gender & Gesture Control', frame)
    
    # Reset listening state after a short time
    if listening_for_command and (current_time - last_listening_state_change > 3.0):
        listening_for_command = False
    
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r') and not vts_connected:
        # Manual retry of VTube Studio authentication
        if try_manual_authentication():
            print("VTube Studio connection established!")
        else:
            print("Failed to connect to VTube Studio. Please check the application.")

# Clean up
voice_command_queue.put("EXIT")
cap.release()
cv2.destroyAllWindows()