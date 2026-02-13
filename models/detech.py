import cv2
import time
import numpy as np
import mediapipe as mp
import subprocess
import os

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

# Initialize video capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera")
    exit(1)

prev_time = 0
curr_time = 0
last_gesture_time = 0
gesture_cooldown = 1.0  # seconds between gesture actions

print("Starting video capture. Press 'q' to quit.")
print("Gesture Controls:")
print("- Thumbs Up: Volume Up")
print("- Thumbs Down: Volume Down")
print("- Peace Sign (V): Play/Pause")
print("- OK Sign: Next Track")
print("- Fist: Previous Track")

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
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            ring_tip = hand_landmarks.landmark[16]
            pinky_tip = hand_landmarks.landmark[20]
            wrist = hand_landmarks.landmark[0]
            
            thumb_y = int(thumb_tip.y * h)
            index_y = int(index_tip.y * h)
            middle_y = int(middle_tip.y * h)
            ring_y = int(ring_tip.y * h)
            pinky_y = int(pinky_tip.y * h)
            wrist_y = int(wrist.y * h)
            
            # Check if enough time has passed since last gesture
            if current_time - last_gesture_time > gesture_cooldown:
                
                # Thumbs Up (Volume Up)
                if thumb_y < index_y and thumb_y < middle_y and thumb_y < ring_y and thumb_y < pinky_y:
                    cv2.putText(frame, "Gesture: Thumbs Up (Volume Up)", (50, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                    set_mac_volume('up')
                    last_gesture_time = current_time
                    print("Volume Increased")
                
                # Thumbs Down (Volume Down)
                elif thumb_y > index_y + 40 and thumb_y > middle_y and thumb_y > ring_y and thumb_y > pinky_y:
                    cv2.putText(frame, "Gesture: Thumbs Down (Volume Down)", (50, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
                    set_mac_volume('down')
                    last_gesture_time = current_time
                    print("Volume Decreased")
                
                # Peace Sign/V Sign (Play/Pause) - Index and middle finger up, others down
                elif (index_y < wrist_y and middle_y < wrist_y and 
                      ring_y > wrist_y and pinky_y > wrist_y and thumb_y > wrist_y):
                    cv2.putText(frame, "Gesture: Peace Sign (Play/Pause)", (50, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
                    control_media('playpause')
                    last_gesture_time = current_time
                    print("Play/Pause Toggled")
                
                # OK Sign (Next Track) - Thumb and index finger touching, others extended
                elif (abs(thumb_tip.x - index_tip.x) * w < 30 and 
                      middle_y < wrist_y and ring_y < wrist_y and pinky_y < wrist_y):
                    cv2.putText(frame, "Gesture: OK Sign (Next Track)", (50, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2, cv2.LINE_AA)
                    control_media('next')
                    last_gesture_time = current_time
                    print("Next Track")
                
                # Fist (Previous Track) - All fingers curled
                elif (index_y > wrist_y and middle_y > wrist_y and 
                      ring_y > wrist_y and pinky_y > wrist_y and thumb_y > wrist_y):
                    cv2.putText(frame, "Gesture: Fist (Previous Track)", (50, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                    control_media('previous')
                    last_gesture_time = current_time
                    print("Previous Track")
    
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
    
    # Instructions
    cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    cv2.imshow('Face, Hand Landmarks, Age/Gender & Gesture Control', frame)
    
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()