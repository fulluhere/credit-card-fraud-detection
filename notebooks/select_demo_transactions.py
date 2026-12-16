
import json
from pathlib import Path

import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "fraud_detection_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "demo_transactions.json"


# Load model and metadata
model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

threshold = float(metadata["threshold"])
features = metadata["features"]


# Load held-out test data
df = pd.read_csv(TEST_PATH)

X_test = df[features]
y_test = df["Class"]

# Predict fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)


# Select correctly classified examples
legitimate_indices = df.index[
    (y_test == 0) & (predictions == 0)
]

fraud_indices = df.index[
    (y_test == 1) & (predictions == 1)
]

if len(legitimate_indices) == 0 or len(fraud_indices) == 0:
    raise ValueError("Could not find correctly classified examples.")


# Select a low-probability legitimate example
legitimate_idx = probabilities[legitimate_indices].argmin()
legitimate_idx = legitimate_indices[legitimate_idx]

# Select a high-probability correctly detected fraud example
fraud_idx = probabilities[fraud_indices].argmax()
fraud_idx = fraud_indices[fraud_idx]


# Build demo transactions
demo_data = {}

for name, idx in [
    ("legitimate", legitimate_idx),
    ("fraud", fraud_idx)
]:
    transaction = df.loc[idx, features].to_dict()

    demo_data[name] = {
        "actual_class": int(y_test.loc[idx]),
        "model_probability": float(probabilities[idx]),
        "features": {
            key: float(value)
            for key, value in transaction.items()
        }
    }


# Save examples separately
with open(OUTPUT_PATH, "w") as file:
    json.dump(demo_data, file, indent=4)


# Display results
print("DEMO TRANSACTIONS SELECTED")
print("--------------------------")

print(
    "Legitimate example:",
    "Actual =", int(y_test.loc[legitimate_idx]),
    "| Probability =", round(float(probabilities[legitimate_idx]), 6)
)

print(
    "Fraud example:",
    "Actual =", int(y_test.loc[fraud_idx]),
    "| Probability =", round(float(probabilities[fraud_idx]), 6)
)

print("\nSaved to:", OUTPUT_PATH)
