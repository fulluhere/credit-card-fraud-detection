
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score,
    roc_auc_score
)

# 1. Load datasets
train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

# 2. Separate features (X) and target (y)
X_train = train.drop("Class", axis=1)
y_train = train["Class"]

X_val = val.drop("Class", axis=1)
y_val = val["Class"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# 3. Create Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

# 4. Train the model
print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")

# 5. Predict fraud probabilities
y_prob = model.predict_proba(X_val)[:, 1]

# 6. Convert probabilities into predictions
y_pred = (y_prob >= 0.5).astype(int)

# 7. Evaluate the model
print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

print("PR-AUC (Average Precision):",
      average_precision_score(y_val, y_prob))

print("ROC-AUC:",
      roc_auc_score(y_val, y_prob))



from sklearn.metrics import precision_score, recall_score

print("\nTHRESHOLD COMPARISON")
print("-" * 65)
print(f"{'Threshold':<12}{'Precision':<12}{'Recall':<12}{'FP':<12}{'FN':<12}")

for threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:

    predictions = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions
    ).ravel()

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    print(
        f"{threshold:<12.2f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{fp:<12}"
        f"{fn:<12}"
    )


# Save validation predictions
results = pd.DataFrame({
    "actual": y_val,
    "fraud_probability": y_prob
})

results.to_csv(
    "data/processed/logistic_validation_predictions.csv",
    index=False
)

print("\nLogistic Regression predictions saved successfully!")
