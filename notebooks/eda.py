
import pandas as pd

# Load the training dataset
df = pd.read_csv("data/processed/train.csv")

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)

# 1. Dataset dimensions
print("\nShape:", df.shape)

# 2. Column information
print("\nColumns:")
print(df.columns.tolist())

# 3. Missing values
print("\nMissing values:")
print(df.isnull().sum().sum())

# 4. Class distribution
print("\nClass distribution:")
print(df["Class"].value_counts())

print("\nClass percentages:")
print(df["Class"].value_counts(normalize=True) * 100)

# 5. Statistical summary
print("\nStatistical summary:")
print(df[["Time", "Amount", "Class"]].describe())



import matplotlib.pyplot as plt

# Separate legitimate and fraudulent transactions
normal = df[df["Class"] == 0]
fraud = df[df["Class"] == 1]

# Graph 1: Transaction amount distribution
plt.figure(figsize=(10, 5))
plt.hist(df["Amount"], bins=100)
plt.title("Distribution of Transaction Amounts")
plt.xlabel("Transaction Amount")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.show()

# Graph 2: Amount comparison
plt.figure(figsize=(10, 5))
plt.boxplot(
    [normal["Amount"], fraud["Amount"]],
    tick_labels=["Legitimate", "Fraud"]
)
plt.title("Transaction Amount: Legitimate vs Fraud")
plt.ylabel("Transaction Amount")
plt.tight_layout()
plt.show()



import numpy as np

# Numerical comparison of transaction amounts
print("\nAmount comparison by class:")
print(
    df.groupby("Class")["Amount"]
    .agg(["count", "mean", "median", "min", "max"])
)

# Log-transformed boxplot
plt.figure(figsize=(9, 5))

plt.boxplot(
    [
        np.log1p(normal["Amount"]),
        np.log1p(fraud["Amount"])
    ],
    tick_labels=["Legitimate", "Fraud"]
)

plt.title("Log-Transformed Transaction Amounts")
plt.ylabel("log(1 + Transaction Amount)")
plt.tight_layout()
plt.show()
