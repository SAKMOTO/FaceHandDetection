import os
import time
import threading
from queue import Queue

import cv2
import mediapipe as mp
import pyttsx3
import speech_recognition as sr
from nomic import GPT4All

# ---------------------- GPT4All API ----------------------
client = Client(api_key="nk-3YMrCrIB7yRgTnYVWhqhKHy7ih8hwwAgwGKQHyp6GKg")

gpt = GPT4All(api_key=API_KEY)

# ---------------------- MediaPipe Setup ----------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands_detector = mp_hands.Hands(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ---------------------- TTS Setup ----------------------
engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

# ---------------------- State & Queues ----------------------
STATE_IDLE = "IDLE"
STATE_LISTENING = "LISTENING"
STATE_SPEAKING = "SPEAKING"

assistant_state = STATE_IDLE
state_lock = threading.Lock()
voice_command_queue = Queue()

# ---------------------- Helper Functions ----------------------
def speak(text):
    """Speak text asynchronously"""
    def tts():
        global assistant_state
        with state_lock:
            assistant_state = STATE_SPEAKING
        engine.say(text)
        engine.runAndWait()
        with state_lock:
            assistant_state = STATE_IDLE
    threading.Thread(target=tts, daemon=True).start()

def recognize_speech():
    """Record audio and convert to text"""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            text = recognizer.recognize_google(audio)
            print("You said:", text)
            return text
        except Exception:
            return ""

def ask_gpt4all(prompt):
    """Get response from GPT4All API"""
    try:
        response = gpt.generate(prompt)
        return response
    except Exception as e:
        return f"GPT error: {e}"

# ---------------------- Voice Listener Thread ----------------------
def voice_listener_thread():
    global assistant_state
    while True:
        if not voice_command_queue.empty():
            command = voice_command_queue.get()
            if command == "LISTEN":
                with state_lock:
                    assistant_state = STATE_LISTENING
                query = recognize_speech()
                if query:
                    if any(x in query.lower() for x in ["bye", "exit", "quit"]):
                        speak("Goodbye!")
                        break
                    answer = ask_gpt4all(query)
                    print("Assistant:", answer)
                    speak(answer)
            elif command == "EXIT":
                break
        time.sleep(0.1)

listener_thread = threading.Thread(target=voice_listener_thread, daemon=True)
listener_thread.start()

# ---------------------- Gesture Detection ----------------------
palm_hold_time_required = 0.5  # seconds
palm_hold_time = 0

cap = cv2.VideoCapture(0)
prev_time = 0

print("Starting video capture. Press 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False

    results = hands_detector.process(image_rgb)
    image_rgb.flags.writeable = True
    frame = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            h, w, _ = frame.shape
            wrist_y = int(hand_landmarks.landmark[0].y * h)
            index_y = int(hand_landmarks.landmark[8].y * h)
            middle_y = int(hand_landmarks.landmark[12].y * h)
            ring_y = int(hand_landmarks.landmark[16].y * h)
            pinky_y = int(hand_landmarks.landmark[20].y * h)
            thumb_y = int(hand_landmarks.landmark[4].y * h)

            # Open Palm Detection
            if all(finger < wrist_y for finger in [index_y, middle_y, ring_y, pinky_y, thumb_y]):
                palm_hold_time += 1/30
                if palm_hold_time >= palm_hold_time_required:
                    with state_lock:
                        if assistant_state == STATE_IDLE:
                            voice_command_queue.put("LISTEN")
                    cv2.putText(frame, "Voice Command: ON", (50, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                palm_hold_time = 0

    # FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Assistant State Display
    with state_lock:
        status = assistant_state
    cv2.putText(frame, f"Assistant State: {status}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Gesture Voice Assistant", frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Cleanup
voice_command_queue.put("EXIT")
cap.release()
cv2.destroyAllWindows()
