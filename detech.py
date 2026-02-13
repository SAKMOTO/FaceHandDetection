import cv2
import time
import numpy as np
import mediapipe as mp
import os

# Create models directory if it doesn't exist
MODEL_DIR = "models"
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# Paths to model files
FACE_PROTO = os.path.join(MODEL_DIR, "opencv_face_detector.pbtxt")
FACE_MODEL = os.path.join(MODEL_DIR, "opencv_face_detector_uint8.pb")
AGE_PROTO = os.path.join(MODEL_DIR, "age_deploy.prototxt")
AGE_MODEL = os.path.join(MODEL_DIR, "age_net.caffemodel")
GENDER_PROTO = os.path.join(MODEL_DIR, "gender_deploy.prototxt")
GENDER_MODEL = os.path.join(MODEL_DIR, "gender_net.caffemodel")

# Check if all model files exist
required_files = [FACE_PROTO, FACE_MODEL, AGE_PROTO, AGE_MODEL, GENDER_PROTO, GENDER_MODEL]
missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    print("Error: The following model files are missing:")
    for file in missing_files:
        print(f"  - {file}")
    print("\nPlease download these files and place them in the 'models' folder.")
    print("You can find them at:")
    print("1. Face detection models:")
    print("   - opencv_face_detector.pbtxt")
    print("   - opencv_face_detector_uint8.pb")
    print("2. Age and gender models:")
    print("   - age_deploy.prototxt")
    print("   - age_net.caffemodel")
    print("   - gender_deploy.prototxt")
    print("   - gender_net.caffemodel")
    exit(1)

# Load age/gender detection networks
try:
    faceNet = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
    ageNet = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
    genderNet = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)
    print("Successfully loaded all models")
except Exception as e:
    print(f"Error loading models: {e}")
    exit(1)

# Model parameters
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
genderList = ['Male', 'Female']

# Initialize MediaPipe Holistic model
mp_holistic = mp.solutions.holistic
holistic_model = mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize drawing utilities
mp_drawing = mp.solutions.drawing_utils

# Helper function for face detection
def getFaceBox(net, frame, conf_threshold=0.7):
    frameHeight = frame.shape[0]
    frameWidth = frame.shape[1]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], True, False)
    net.setInput(blob)
    detections = net.forward()
    bboxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            bboxes.append([x1, y1, x2, y2])
    return bboxes

# Function to predict age and gender
def predict_age_gender(face):
    blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
    
    # Gender prediction
    genderNet.setInput(blob)
    genderPreds = genderNet.forward()
    gender = genderList[genderPreds[0].argmax()]
    
    # Age prediction
    ageNet.setInput(blob)
    agePreds = ageNet.forward()
    age = ageList[agePreds[0].argmax()]
    
    return gender, age

# Initialize video capture
capture = cv2.VideoCapture(0)

if not capture.isOpened():
    print("Error: Could not open camera")
    exit(1)

# Initializing current time and precious time for calculating the FPS
previousTime = 0
currentTime = 0

# Padding for face detection
padding = 20

print("Starting video capture. Press 'q' to quit.")

while capture.isOpened():
    # Capture frame by frame
    ret, frame = capture.read()
    
    if not ret:
        print("Failed to grab frame")
        break

    # Resizing the frame for better view
    frame = cv2.resize(frame, (800, 600))
    
    # Flip frame horizontally for a mirror effect
    frame = cv2.flip(frame, 1)

    # Convert the frame from BGR to RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Making predictions using holistic model
    image.flags.writeable = False
    results = holistic_model.process(image)
    image.flags.writeable = True

    # Convert back the RGB image to BGR
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Detect faces for age/gender prediction
    bboxes = getFaceBox(faceNet, image)
    
    # Process each detected face for age/gender prediction
    for bbox in bboxes:
        # Extract face region
        face = image[max(0, bbox[1]-padding):min(bbox[3]+padding, image.shape[0]-1),
                    max(0, bbox[0]-padding):min(bbox[2]+padding, image.shape[1]-1)]
        
        if face.size == 0:
            continue
            
        # Predict age and gender
        try:
            gender, age = predict_age_gender(face)
            
            # Draw rectangle around face
            cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # Display age and gender
            label = f"{gender}, {age}"
            cv2.putText(image, label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        except Exception as e:
            print(f"Error in age/gender prediction: {e}")

    # Drawing the Facial Landmarks
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.face_landmarks,
            mp_holistic.FACEMESH_CONTOURS,
            mp_drawing.DrawingSpec(
                color=(255, 0, 255),
                thickness=1,
                circle_radius=1
            ),
            mp_drawing.DrawingSpec(
                color=(0, 255, 255),
                thickness=1,
                circle_radius=1
            )
        )

    # Drawing Right hand Land Marks
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, 
            results.right_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
        )

    # Drawing Left hand Land Marks
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, 
            results.left_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
        )
    
    # Calculating the FPS
    currentTime = time.time()
    fps = 1 / (currentTime - previousTime) if (currentTime - previousTime) > 0 else 0
    previousTime = currentTime
    
    # Displaying FPS on the image
    cv2.putText(image, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Display instructions
    cv2.putText(image, "Press 'q' to quit", (10, image.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Display the resulting image
    cv2.imshow("Face, Hand Landmarks & Age/Gender Detection", image)

    # Enter key 'q' to break the loop
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# When all the process is done
# Release the capture and destroy all windows
capture.release()
cv2.destroyAllWindows()