
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score,
    roc_auc_score
)

# 1. Load saved model and metadata
model = joblib.load("models/fraud_detection_model.pkl")

with open("models/model_metadata.json", "r") as file:
    metadata = json.load(file)

threshold = metadata["threshold"]

# 2. Load untouched test data
test = pd.read_csv("data/processed/test.csv")

X_test = test.drop("Class", axis=1)
y_test = test["Class"]

# 3. Generate fraud probabilities
print("Evaluating on unseen test data...")

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= threshold).astype(int)

# 4. Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

print("\nFINAL TEST RESULTS")
print("=" * 50)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print(f"PR-AUC:  {average_precision_score(y_test, y_prob):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

print("\nFraud Detection Summary:")
print(f"True Positives (detected fraud): {tp}")
print(f"False Positives (false alarms):  {fp}")
print(f"False Negatives (missed fraud):  {fn}")
print(f"True Negatives (correct legit):  {tn}")

print(f"\nThreshold used: {threshold}")
