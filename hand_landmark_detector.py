import cv2
import mediapipe as mp

# --- Setup ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,   # False = treat as video stream (faster)
    max_num_hands=1,           # Only track one hand
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)  # 0 = your default webcam

print("Camera started. Press Q to quit.")

while True:
    success, frame = cap.read()
    if not success:
        print("Could not read from webcam.")
        break

    # Flip so it acts like a mirror (more natural)
    frame = cv2.flip(frame, 1)

    # MediaPipe needs RGB, but OpenCV gives BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # Draw the 21 landmarks and connections on the frame
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Print the (x, y, z) coordinates of each landmark
            # Landmark 0 = wrist, 4 = thumb tip, 8 = index tip, etc.
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, _ = frame.shape
                px, py = int(lm.x * w), int(lm.y * h)  # Convert to pixel coords

                # Highlight just the fingertips (landmarks 4, 8, 12, 16, 20)
                if id in [4, 8, 12, 16, 20]:
                    cv2.circle(frame, (px, py), 10, (0, 255, 0), cv2.FILLED)

        cv2.putText(frame, "Hand detected!", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No hand detected", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Hand Landmark Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Camera closed.")