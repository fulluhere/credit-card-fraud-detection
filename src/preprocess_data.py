import pandas as pd
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

# Load raw dataset
df = pd.read_csv(RAW_DATA_PATH)

print("Original rows:", len(df))
print("Original fraud cases:", int(df["Class"].sum()))

# Remove exact duplicate transactions
df = df.drop_duplicates()

# Sort transactions chronologically
df = df.sort_values("Time").reset_index(drop=True)

print("\nRows after duplicate removal:", len(df))
print("Fraud cases after duplicate removal:", int(df["Class"].sum()))

# Chronological 70:15:15 split
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end]
validation = df.iloc[train_end:val_end]
test = df.iloc[val_end:]

# Save datasets
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_files = [
    OUTPUT_DIR / "train.csv",
    OUTPUT_DIR / "validation.csv",
    OUTPUT_DIR / "test.csv"
]

if any(path.exists() for path in output_files):
    raise FileExistsError(
        "Existing split files found. Remove or back them up before regenerating."
    )

train.to_csv(output_files[0], index=False)
validation.to_csv(output_files[1], index=False)
test.to_csv(output_files[2], index=False)

# Print split summary
for name, split in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    print(
        f"{name}: {len(split)} rows | "
        f"Frauds: {int(split['Class'].sum())}"
    )

print("\nPreprocessing completed successfully!")
