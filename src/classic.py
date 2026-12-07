
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models" / "classical"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Load datasets

print("Loading datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")


def prepare_data(df):
    df = df.dropna(subset=["text", "label"])

    texts = df["text"].astype(str)
    labels = df["label"].astype(int)

    return texts, labels


X_train, y_train = prepare_data(train_df)
X_val, y_val = prepare_data(val_df)
X_test, y_test = prepare_data(test_df)

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))


# TF-IDF features

def create_features():

    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        sublinear_tf=True
    )

    return FeatureUnion([
        ("word", word_tfidf),
        ("char", char_tfidf)
    ])


# Models

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "LinearSVC": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}


# Train and compare models

results = []

best_model = None
best_model_name = None
best_f1 = -1


for name, classifier in models.items():

    print(f"\nTraining {name}...")

    model = Pipeline([
        ("features", create_features()),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Validation Precision: {precision:.4f}")
    print(f"Validation Recall: {recall:.4f}")
    print(f"Validation F1-score: {f1:.4f}")

    # Save the complete pipeline

    model_path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(model, model_path)

    print(f"Saved: {model_path}")

    results.append({
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name


# Save validation results

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "classical_validation.csv",
    index=False
)

print("\nModel comparison:")
print(results_df.sort_values("f1", ascending=False).to_string(index=False))

print(f"\nBest model: {best_model_name}")


# Save the best model

joblib.dump(
    best_model,
    MODEL_DIR / "best_classical_model.joblib"
)


# Evaluate the best model on test data

print("\nEvaluating the best model on test data...")

test_predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(
    y_test, test_predictions, zero_division=0
)
recall = recall_score(
    y_test, test_predictions, zero_division=0
)
f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

print("\nTest Results")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Human", "AI"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
))


# Save test results

pd.DataFrame([{
    "model": best_model_name,
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1
}]).to_csv(
    RESULT_DIR / "classical_test_results.csv",
    index=False
)


print("\nTraining completed!")
