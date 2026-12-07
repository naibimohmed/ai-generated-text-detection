
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed.csv"

# Load dataset
print("Loading dataset...")

df = pd.read_csv(INPUT_PATH)

# Check columns
required_columns = {"document_id", "text", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError("processed.csv must contain document_id, text and label")

# Split 15% for testing
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    split1.split(df, groups=df["document_id"])
)

train_val = df.iloc[train_val_idx]
test = df.iloc[test_idx]

# Split remaining data into 70% train and 15% validation
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15 / 0.85,
    random_state=42
)

train_idx, val_idx = next(
    split2.split(train_val, groups=train_val["document_id"])
)

train = train_val.iloc[train_idx]
validation = train_val.iloc[val_idx]

# Check document leakage
train_ids = set(train["document_id"])
val_ids = set(validation["document_id"])
test_ids = set(test["document_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

# Remove document_id from model files
train = train[["text", "label"]]
validation = validation[["text", "label"]]
test = test[["text", "label"]]

# Save datasets
train.to_csv(
    BASE_DIR / "data" / "train.csv",
    index=False,
    encoding="utf-8-sig"
)

validation.to_csv(
    BASE_DIR / "data" / "validation.csv",
    index=False,
    encoding="utf-8-sig"
)

test.to_csv(
    BASE_DIR / "data" / "test.csv",
    index=False,
    encoding="utf-8-sig"
)

# Results
print("\nSplitting completed!")

print("\nDataset sizes:")
print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

print("\nLabel distribution:")

for name, dataset in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    print(f"\n{name}:")
    print(dataset["label"].value_counts().sort_index())

print("\nNo document leakage detected!")
print("Files saved successfully.")
