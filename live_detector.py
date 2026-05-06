import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque

# --- Load model ---
with open("asl_model.pkl", "rb") as f:
    model = pickle.load(f)

print("Model loaded. Starting webcam...")

# --- Setup MediaPipe ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Smoothing buffer
SMOOTHING_BUFFER = 10
prediction_buffer = deque(maxlen=SMOOTHING_BUFFER)

# Sentence builder
current_sentence = ""
stable_count = 0
last_stable_letter = ""
STABLE_THRESHOLD = 40

print("Controls:")
print("  SPACE - add space to sentence")
print("  BACKSPACE - delete last character")
print("  C - clear sentence")
print("  Q - quit\n")

# --- Normalization (must match train_model.py exactly) ---
def normalize_landmarks(row):
    landmarks = np.array(row).reshape(21, 3)
    wrist = landmarks[0]
    landmarks = landmarks - wrist
    scale = np.linalg.norm(landmarks[9])
    if scale > 0:
        landmarks = landmarks / scale
    return landmarks.flatten()

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    predicted_letter = None
    confidence = 0.0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract and normalize landmarks
            row = []
            for lm in hand_landmarks.landmark:
                row += [lm.x, lm.y, lm.z]

            normalized = normalize_landmarks(row)
            input_data = normalized.reshape(1, -1)

            predicted_letter = model.predict(input_data)[0]
            probs = model.predict_proba(input_data)[0]
            confidence = max(probs) * 100

            prediction_buffer.append(predicted_letter)

    # Smoothed prediction
    smoothed_letter = None
    if prediction_buffer:
        smoothed_letter = max(set(prediction_buffer), key=prediction_buffer.count)

    # Stability tracking for auto-add
    if smoothed_letter and smoothed_letter == last_stable_letter:
        stable_count += 1
    else:
        stable_count = 0
        last_stable_letter = smoothed_letter

    # Auto-add when held steady
    if stable_count >= STABLE_THRESHOLD and smoothed_letter:
        if not current_sentence or current_sentence[-1] != smoothed_letter:
            current_sentence += smoothed_letter
        stable_count = 0

    # --- Draw UI ---
    h, w, _ = frame.shape

    # Top panel
    cv2.rectangle(frame, (0, 0), (w, 90), (30, 30, 30), -1)

    if smoothed_letter:
        cv2.putText(frame, smoothed_letter, (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 100), 4)

        # Confidence bar
        bar_width = int((confidence / 100) * 200)
        cv2.rectangle(frame, (120, 20), (320, 45), (80, 80, 80), -1)
        color = (0, 255, 0) if confidence > 80 else (0, 165, 255) if confidence > 60 else (0, 0, 255)
        cv2.rectangle(frame, (120, 20), (120 + bar_width, 45), color, -1)
        cv2.putText(frame, f"{confidence:.0f}%", (330, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Stability bar
        stability = min(stable_count / STABLE_THRESHOLD, 1.0)
        stab_width = int(stability * 200)
        cv2.rectangle(frame, (120, 55), (320, 75), (80, 80, 80), -1)
        cv2.rectangle(frame, (120, 55), (120 + stab_width, 75), (255, 200, 0), -1)
        cv2.putText(frame, "Hold...", (330, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    else:
        cv2.putText(frame, "Show your hand", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)

    # Bottom panel
    cv2.rectangle(frame, (0, h - 80), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, "Sentence:", (10, h - 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    cv2.putText(frame, current_sentence if current_sentence else "...", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, "SPACE=space  BKSP=delete  C=clear  Q=quit", (10, h - 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

    cv2.imshow("ASL Sign Language Interpreter", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        current_sentence += " "
    elif key == 8:  # Backspace
        current_sentence = current_sentence[:-1]
    elif key == ord('c'):
        current_sentence = ""

cap.release()
cv2.destroyAllWindows()
print("Final sentence:", current_sentence)