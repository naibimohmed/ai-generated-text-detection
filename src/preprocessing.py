
from pathlib import Path
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ALHD_Main.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed.csv"

GENERATORS = [
    "GPT-3.5-T",
    "GEMINI-2.5-F",
    "COMMAND-R"
]

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

df = df[["document_id", "generator", "text"]]
df = df.dropna(subset=["document_id", "generator", "text"])

df["text"] = df["text"].astype(str).str.strip()
df["generator"] = df["generator"].astype(str).str.strip()

df = df[df["text"] != ""]

# 2. Get Human texts
human = df[df["generator"] == "HUMAN"]

# One Human text per document_id
human = human.drop_duplicates(subset="document_id")

print("Number of Human texts:", len(human))

# 3. Get AI texts
ai = df[df["generator"].isin(GENERATORS)]

# One text per document_id and generator
ai = ai.drop_duplicates(
    subset=["document_id", "generator"]
)

# 4. Convert AI data into columns
ai = ai.pivot(
    index="document_id",
    columns="generator",
    values="text"
).reset_index()

# 5. Keep documents with all 3 generators
ai = ai.dropna(subset=GENERATORS)

# 6. Match Human and AI using document_id
matched = human.merge(
    ai,
    on="document_id",
    how="inner"
)

print("Documents with all generators:", len(matched))

# 7. Shuffle documents
matched = matched.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# 8. Distribute generators equally
n = len(matched)
base = n // 3
remainder = n % 3

generator_counts = [
    base + (1 if i < remainder else 0)
    for i in range(3)
]

assignment = []

for generator, count in zip(GENERATORS, generator_counts):
    assignment.extend([generator] * count)

# Shuffle generator assignments
assignment = pd.Series(assignment).sample(
    frac=1,
    random_state=42
).tolist()

# 9. Create Human samples
human_data = pd.DataFrame({
    "document_id": matched["document_id"],
    "text": matched["text"],
    "label": 0
})

# 10. Create AI samples
ai_texts = []

for i in range(n):
    generator = assignment[i]
    ai_texts.append(matched.at[i, generator])

ai_data = pd.DataFrame({
    "document_id": matched["document_id"],
    "text": ai_texts,
    "label": 1
})

# 11. Combine Human and AI
final_df = pd.concat(
    [human_data, ai_data],
    ignore_index=True
)

# 12. Shuffle final dataset
final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# 13. Save CSV
final_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

# 14. Results
print("\nPreprocessing completed!")
print("Final dataset shape:", final_df.shape)

print("\nLabel distribution:")
print(final_df["label"].value_counts().sort_index())

print("\nAI generator distribution:")
print(pd.Series(assignment).value_counts())

print("\nSaved to:", OUTPUT_PATH)
