
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier

# 1. Load training and validation data
train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

X_train = train.drop("Class", axis=1)
y_train = train["Class"]

X_val = val.drop("Class", axis=1)

# 2. Train the same Random Forest model
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    class_weight={0: 1, 1: scale_weight},
    n_jobs=-1,
    random_state=42
)

print("Training Random Forest...")
model.fit(X_train, y_train)
print("Training completed!")

# 3. Select 200 validation transactions
X_sample = X_val.sample(
    n=min(200, len(X_val)),
    random_state=42
)

# 4. Calculate SHAP values
print("Calculating SHAP values...")

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

# Select fraud-class SHAP values if output has a class dimension
if len(shap_values.values.shape) == 3:
    shap_values = shap_values[:, :, 1]

print("SHAP calculation completed!")

# 5. Global feature importance plot
shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.savefig(
    "data/processed/shap_summary.png",
    bbox_inches="tight",
    dpi=150
)
plt.close()

# 6. Overall feature importance bar plot
shap.plots.bar(shap_values, max_display=15, show=False)
plt.savefig(
    "data/processed/shap_feature_importance.png",
    bbox_inches="tight",
    dpi=150
)
plt.close()

print("SHAP plots saved successfully!")

# 7. Print numerical SHAP feature importance
import numpy as np

importance = np.abs(shap_values.values).mean(axis=0)

shap_importance = pd.DataFrame({
    "Feature": X_sample.columns,
    "Mean_SHAP_Importance": importance
})

shap_importance = shap_importance.sort_values(
    by="Mean_SHAP_Importance",
    ascending=False
)

print("\nTOP 15 SHAP FEATURES")
print(shap_importance.head(15).to_string(index=False))
