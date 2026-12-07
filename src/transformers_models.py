
import argparse
from pathlib import Path

import pandas as pd
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models" / "transformers"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Available models
MODELS = {
    "arabert": "aubmindlab/bert-base-arabertv02",
    "marbert": "UBC-NLP/MARBERTv2",
    "xlmr": "FacebookAI/xlm-roberta-base"
}

MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5


# Load datasets
def load_data():
    print("Loading datasets...")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    def clean_dataset(df):
        df = df.dropna(subset=["text", "label"]).copy()
        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].astype(int)
        return df

    return (
        clean_dataset(train_df),
        clean_dataset(val_df),
        clean_dataset(test_df)
    )


# Prepare text for AraBERT
def preprocess_text(text, model_name):
    if model_name == "arabert":
        from arabert.preprocess import ArabertPreprocessor

        preprocessor = ArabertPreprocessor(
            model_name="aubmindlab/bert-base-arabertv02"
        )
        return preprocessor.preprocess(text)

    return text


# Calculate metrics
def calculate_metrics(eval_pred):
    predictions, labels = eval_pred

    predictions = predictions.argmax(axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        )
    }


# Train one transformer
def train_model(model_name, train_df, val_df, test_df):

    model_id = MODELS[model_name]

    print("\n" + "=" * 50)
    print(f"Training {model_name.upper()}")
    print("=" * 50)

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Apply preprocessing
    print("Preparing texts...")

    train_texts = [
        preprocess_text(text, model_name)
        for text in train_df["text"]
    ]

    val_texts = [
        preprocess_text(text, model_name)
        for text in val_df["text"]
    ]

    test_texts = [
        preprocess_text(text, model_name)
        for text in test_df["text"]
    ]

    # Convert data to Hugging Face datasets
    train_dataset = Dataset.from_dict({
        "text": train_texts,
        "label": train_df["label"].tolist()
    })

    val_dataset = Dataset.from_dict({
        "text": val_texts,
        "label": val_df["label"].tolist()
    })

    test_dataset = Dataset.from_dict({
        "text": test_texts,
        "label": test_df["label"].tolist()
    })

    # Tokenization
    def tokenize_data(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    print("Tokenizing datasets...")

    train_dataset = train_dataset.map(
        tokenize_data,
        batched=True,
        remove_columns=["text"]
    )

    val_dataset = val_dataset.map(
        tokenize_data,
        batched=True,
        remove_columns=["text"]
    )

    test_dataset = test_dataset.map(
        tokenize_data,
        batched=True,
        remove_columns=["text"]
    )

    # Load classification model
    print("Loading model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=2,
        id2label={
            0: "Human",
            1: "AI"
        },
        label2id={
            "Human": 0,
            "AI": 1
        }
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    output_dir = MODEL_DIR / model_name

    # Training configuration
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),

        num_train_epochs=EPOCHS,

        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,

        learning_rate=LEARNING_RATE,
        weight_decay=0.01,

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,

        logging_steps=100,

        fp16=torch.cuda.is_available(),

        report_to="none",
        seed=42
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=calculate_metrics,
        tokenizer=tokenizer
    )

    # Training
    print("\nStarting training...")
    trainer.train()

    # Save best model and tokenizer
    print("\nSaving model...")

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Validation results
    val_results = trainer.evaluate()

    # Test evaluation
    print("\nEvaluating on test dataset...")

    test_results = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test"
    )

    print("\nTest Results:")
    for key, value in test_results.items():
        if key.startswith("test_"):
            print(f"{key}: {value:.4f}")

    return {
        "model": model_name,
        "accuracy": test_results["test_accuracy"],
        "precision": test_results["test_precision"],
        "recall": test_results["test_recall"],
        "f1": test_results["test_f1"]
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["arabert", "marbert", "xlmr"]
    )

    args = parser.parse_args()

    set_seed(42)

    train_df, val_df, test_df = load_data()

    print("\nDataset sizes:")
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    result = train_model(
        args.model,
        train_df,
        val_df,
        test_df
    )

    # Save results
    results_file = RESULT_DIR / "transformer_results.csv"

    new_results = pd.DataFrame([result])

    if results_file.exists():
        old_results = pd.read_csv(results_file)
        old_results = old_results[
            old_results["model"] != args.model
        ]
        new_results = pd.concat(
            [old_results, new_results],
            ignore_index=True
        )

    new_results.to_csv(results_file, index=False)

    print("\nFinal results:")
    print(new_results.to_string(index=False))

    print("\nTraining completed!")


if __name__ == "__main__":
    main()
