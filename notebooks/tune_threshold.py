
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix
)

models = {
    "Logistic Regression": "data/processed/logistic_validation_predictions.csv",
    "XGBoost": "data/processed/xgboost_validation_predictions.csv",
    "Random Forest": "data/processed/random_forest_validation_predictions.csv"
}

TARGET_RECALL = 0.85

print("\nTHRESHOLD TUNING")
print("=" * 65)
print(f"Target recall: {TARGET_RECALL:.0%}")

results = []

for name, path in models.items():

    df = pd.read_csv(path)

    y_true = df["actual"]
    y_prob = df["fraud_probability"]

    # Calculate precision and recall at every available threshold
    precision, recall, thresholds = precision_recall_curve(
        y_true, y_prob
    )

    # Last precision/recall values have no corresponding threshold
    valid = recall[:-1] >= TARGET_RECALL

    if not valid.any():
        print(f"\n{name}: No threshold meets the recall target.")
        continue

    # Find the highest precision among qualifying thresholds
    eligible_indices = [
        i for i, qualifies in enumerate(valid) if qualifies
    ]

    best_index = max(
        eligible_indices,
        key=lambda i: (precision[i], thresholds[i])
    )

    best_threshold = thresholds[best_index]

    y_pred = (y_prob >= best_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    result = {
        "Model": name,
        "PR-AUC": average_precision_score(y_true, y_prob),
        "Threshold": best_threshold,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "False Positives": fp,
        "Missed Frauds": fn,
        "Detected Frauds": tp
    }

    results.append(result)

print("\nRESULTS")
print("-" * 100)

if results:
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    results_df.to_csv(
        "data/processed/threshold_comparison.csv",
        index=False
    )

    print("\nResults saved to data/processed/threshold_comparison.csv")
else:
    print("No model met the recall target.")
