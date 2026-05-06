import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle

# --- Load Data ---
print("Loading data...")
df = pd.read_csv("hand_data.csv")

print(f"Total samples: {len(df)}")
print(f"Letters collected: {sorted(df['label'].unique())}")

X_raw = df.drop("label", axis=1).values
y = df["label"].values

# --- Normalize Landmarks ---
# The key fix: make all landmarks relative to the wrist (landmark 0)
# and scale by hand size so distance from camera doesn't matter.
#
# Raw data layout: [x0,y0,z0, x1,y1,z1, ..., x20,y20,z20]
# After reshape: each row becomes shape (21, 3)
# We subtract wrist (index 0) from all points → position-independent
# We divide by hand span → size-independent

def normalize_landmarks(X_raw):
    normalized = []
    for row in X_raw:
        landmarks = row.reshape(21, 3)  # 21 points, each with x/y/z

        # Step 1: Subtract wrist position (landmark 0) from all points
        wrist = landmarks[0]
        landmarks = landmarks - wrist

        # Step 2: Scale by the distance between wrist and middle finger base
        # (landmark 9) — this normalizes for hand size and distance from camera
        scale = np.linalg.norm(landmarks[9])
        if scale > 0:
            landmarks = landmarks / scale

        normalized.append(landmarks.flatten())

    return np.array(normalized)

print("\nNormalizing landmarks...")
X = normalize_landmarks(X_raw)
print("Normalization done.")

# --- Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}\n")

# --- Train SVM ---
# Pipeline: StandardScaler (normalizes feature ranges) + SVM
# StandardScaler is important for SVM to work well
print("Training SVM... (may take 30-60 seconds)")
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",       # RBF kernel works best for this type of data
        C=10,               # Regularization — higher = less tolerant of errors
        gamma="scale",      # Auto-scales based on input features
        probability=True,   # Needed for confidence scores in live detector
        random_state=42
    ))
])

model.fit(X_train, y_train)
print("Training done!\n")

# --- Evaluate ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Overall Accuracy: {accuracy * 100:.1f}%\n")
print("Per-letter breakdown:")
print(classification_report(y_test, y_pred))

# --- Save model ---
with open("asl_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as 'asl_model.pkl'")
print("Now run live_detector.py to test it live!")