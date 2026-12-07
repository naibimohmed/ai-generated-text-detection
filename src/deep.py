
from pathlib import Path
from collections import Counter
import re
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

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
MODEL_DIR = ROOT / "models" / "deep"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Training settings

MAX_VOCAB = 50000
MIN_FREQ = 2
MAX_LENGTH = 256

EMBEDDING_DIM = 128
HIDDEN_DIM = 128

BATCH_SIZE = 64
EPOCHS = 8
LEARNING_RATE = 0.001
PATIENCE = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)

print("Device:", DEVICE)


# Load datasets

print("\nLoading datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

for df in [train_df, val_df, test_df]:
    df.dropna(subset=["text", "label"], inplace=True)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# Tokenization

def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text)


# Build vocabulary using training data only

print("\nBuilding vocabulary...")

counter = Counter()

for text in train_df["text"]:
    counter.update(tokenize(text))

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, count in counter.most_common(MAX_VOCAB):
    if count >= MIN_FREQ and word not in vocab:
        vocab[word] = len(vocab)

print("Vocabulary size:", len(vocab))


# Convert text into numbers

def encode_text(text):

    tokens = tokenize(text)

    ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens[:MAX_LENGTH]
    ]

    if not ids:
        ids = [vocab["<UNK>"]]

    return torch.tensor(ids, dtype=torch.long)


# Dataset

class ArabicTextDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        text = encode_text(self.texts[index])

        label = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return text, label


def collate_fn(batch):

    texts, labels = zip(*batch)

    lengths = torch.tensor(
        [len(text) for text in texts],
        dtype=torch.long
    )

    texts = pad_sequence(
        texts,
        batch_first=True,
        padding_value=vocab["<PAD>"]
    )

    labels = torch.stack(labels)

    return texts, lengths, labels


train_loader = DataLoader(
    ArabicTextDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    ArabicTextDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    ArabicTextDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)


# LSTM and BiLSTM model

class TextClassifier(nn.Module):

    def __init__(self, bidirectional=False):

        super().__init__()

        self.bidirectional = bidirectional

        self.embedding = nn.Embedding(
            num_embeddings=len(vocab),
            embedding_dim=EMBEDDING_DIM,
            padding_idx=vocab["<PAD>"]
        )

        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
            bidirectional=bidirectional
        )

        output_size = HIDDEN_DIM * (
            2 if bidirectional else 1
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(output_size, 1)

    def forward(self, x, lengths):

        x = self.embedding(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        if self.bidirectional:
            hidden = torch.cat(
                (hidden[-2], hidden[-1]),
                dim=1
            )
        else:
            hidden = hidden[-1]

        hidden = self.dropout(hidden)

        return self.fc(hidden).squeeze(1)


# Evaluation

def evaluate(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0

    criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():

        for texts, lengths, labels in loader:

            texts = texts.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(texts, lengths)

            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predictions = (
                torch.sigmoid(outputs) >= 0.5
            ).long()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    metrics = {
        "accuracy": accuracy_score(
            all_labels, all_predictions
        ),
        "precision": precision_score(
            all_labels, all_predictions, zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions, zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions, zero_division=0
        ),
        "loss": total_loss / len(loader)
    }

    return metrics, all_labels, all_predictions


# Training

def train_model(name, bidirectional):

    print("\n" + "=" * 45)
    print("Training:", name)
    print("=" * 45)

    model = TextClassifier(
        bidirectional=bidirectional
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_f1 = -1
    patience_counter = 0

    model_path = MODEL_DIR / f"{name.lower()}.pt"

    history = []

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for texts, lengths, labels in train_loader:

            texts = texts.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(texts, lengths)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        val_metrics, _, _ = evaluate(model, val_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_metrics['loss']:.4f} "
            f"| Val F1: {val_metrics['f1']:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_f1": val_metrics["f1"]
        })

        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]

            torch.save({
                "model_state": model.state_dict(),
                "vocab": vocab,
                "config": {
                    "embedding_dim": EMBEDDING_DIM,
                    "hidden_dim": HIDDEN_DIM,
                    "max_length": MAX_LENGTH,
                    "bidirectional": bidirectional
                }
            }, model_path)

            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

    # Load the best model

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state"])

    # Test evaluation

    test_metrics, labels, predictions = evaluate(
        model,
        test_loader
    )

    print("\nTest results:")
    print(test_metrics)

    print("\nClassification report:")

    print(classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Human", "AI"],
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions))

    return {
        "model": name,
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"]
    }, history


# Train both models

results = []
histories = {}

for name, bidirectional in [
    ("LSTM", False),
    ("BiLSTM", True)
]:

    result, history = train_model(
        name,
        bidirectional
    )

    results.append(result)
    histories[name] = history


# Save results

pd.DataFrame(results).to_csv(
    RESULT_DIR / "deep_results.csv",
    index=False
)

with open(
    RESULT_DIR / "deep_history.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        histories,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\nDeep Learning training completed!")
print("Models saved in:", MODEL_DIR)
