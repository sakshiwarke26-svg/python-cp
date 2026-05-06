import cv2
import mediapipe as mp
import csv
import os
import time

# --- Setup ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# All 26 letters to collect
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SAMPLES_PER_LETTER = 150  # How many samples to collect per letter
DATA_FILE = "hand_data.csv"

# Create CSV with headers if it doesn't exist
if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        # 21 landmarks x 3 values (x, y, z) = 63 columns + 1 label column
        headers = []
        for i in range(21):
            headers += [f"x{i}", f"y{i}", f"z{i}"]
        headers.append("label")
        writer.writerow(headers)
    print(f"Created {DATA_FILE}")
else:
    print(f"Appending to existing {DATA_FILE}")

def collect_letter(letter):
    """Collect SAMPLES_PER_LETTER samples for a given letter."""
    sample_count = 0
    collecting = False

    print(f"\n--- Get ready to sign: {letter} ---")
    print(f"Press SPACE to start collecting, Q to quit early\n")

    while sample_count < SAMPLES_PER_LETTER:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # --- Draw UI ---
        # Status bar background
        cv2.rectangle(frame, (0, 0), (640, 80), (50, 50, 50), -1)

        # Current letter and progress
        cv2.putText(frame, f"Letter: {letter}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Samples: {sample_count}/{SAMPLES_PER_LETTER}", (300, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        if not collecting:
            cv2.putText(frame, "Press SPACE to start", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        else:
            cv2.putText(frame, "RECORDING...", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Save sample if collecting
                if collecting:
                    row = []
                    for lm in hand_landmarks.landmark:
                        row += [lm.x, lm.y, lm.z]
                    row.append(letter)

                    with open(DATA_FILE, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(row)

                    sample_count += 1
                    time.sleep(0.05)  # Small delay so samples aren't all identical
        else:
            if collecting:
                cv2.putText(frame, "No hand! Show your hand.", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Progress bar
        progress = int((sample_count / SAMPLES_PER_LETTER) * 620)
        cv2.rectangle(frame, (10, 440), (630, 460), (80, 80, 80), -1)
        cv2.rectangle(frame, (10, 440), (10 + progress, 460), (0, 255, 100), -1)

        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            collecting = True
        elif key == ord('q'):
            return False  # Signal to quit entirely

    print(f"✓ Done collecting {letter} — {sample_count} samples saved.")
    return True  # Signal to continue


# --- Main loop ---
print("=== ASL Data Collection ===")
print(f"Collecting {SAMPLES_PER_LETTER} samples for each of {len(LETTERS)} letters")
print(f"Total samples to collect: {SAMPLES_PER_LETTER * len(LETTERS)}")
print("\nTips for good data:")
print("  - Keep your hand centered in the frame")
print("  - Slightly vary your hand position/angle between letters")
print("  - Use a plain background if possible")
print("  - Make sure lighting is consistent\n")

# Ask which letter to start from (useful if you need to resume)
start_from = input(f"Start from which letter? (A-Z, press Enter for A): ").strip().upper()
if start_from not in LETTERS:
    start_from = "A"

start_index = LETTERS.index(start_from)

for letter in LETTERS[start_index:]:
    should_continue = collect_letter(letter)
    if not should_continue:
        print("\nCollection stopped early. You can resume later from any letter.")
        break
    # Short break between letters
    time.sleep(0.5)

cap.release()
cv2.destroyAllWindows()
print(f"\nDone! Your data is saved in '{DATA_FILE}'")
print("Run train_model.py next to train your classifier.")