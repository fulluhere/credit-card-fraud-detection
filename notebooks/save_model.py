
import os
import json
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

# 1. Load training data only
train = pd.read_csv("data/processed/train.csv")

X_train = train.drop("Class", axis=1)
y_train = train["Class"]

# 2. Calculate class weight
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

# 3. Create the selected Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    class_weight={0: 1, 1: scale_weight},
    n_jobs=-1,
    random_state=42
)

# 4. Train the model
print("Training final Random Forest model...")
model.fit(X_train, y_train)
print("Training completed!")

# 5. Create models directory
os.makedirs("models", exist_ok=True)

# 6. Save trained model
joblib.dump(model, "models/fraud_detection_model.pkl")

# 7. Save threshold and feature information
metadata = {
    "model": "Random Forest",
    "threshold": 0.2934,
    "target_recall": 0.85,
    "features": list(X_train.columns),
    "training_rows": len(X_train),
    "training_frauds": int(y_train.sum())
}

with open("models/model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\nModel saved: models/fraud_detection_model.pkl")
print("Metadata saved: models/model_metadata.json")
