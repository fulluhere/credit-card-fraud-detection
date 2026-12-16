

import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

models = {
    "Logistic Regression": "data/processed/logistic_validation_predictions.csv",
    "XGBoost": "data/processed/xgboost_validation_predictions.csv",
    "Random Forest": "data/processed/random_forest_validation_predictions.csv"
}

threshold = 0.5

print("\nMODEL COMPARISON AT THRESHOLD 0.5")
print("-" * 75)

for name, path in models.items():
    df = pd.read_csv(path)

    y_true = df["actual"]
    y_prob = df["fraud_probability"]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n{name}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Negatives:  {tn}")
