import json

import matplotlib.pyplot as plt
import pandas as pd
import torch

from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ==================================================
# SETTINGS
# ==================================================

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
THRESHOLD = 0.5

DEVICE = torch.device("cpu")

torch.manual_seed(42)

print("Using device:", DEVICE)


# ==================================================
# LOAD CACHED DISTILBERT EMBEDDINGS
# ==================================================

print("\nLoading cached DistilBERT embeddings...")

train_data = torch.load(
    "data/task1/train_embeddings.pt",
    map_location=DEVICE
)

val_data = torch.load(
    "data/task1/val_embeddings.pt",
    map_location=DEVICE
)

test_data = torch.load(
    "data/task1/test_embeddings.pt",
    map_location=DEVICE
)


X_train = train_data["embeddings"].float()
y_train = train_data["labels"].float()

X_val = val_data["embeddings"].float()
y_val = val_data["labels"].float()

X_test = test_data["embeddings"].float()
y_test = test_data["labels"].float()


print("\nDataset shapes:")

print("Train embeddings:", X_train.shape)
print("Train labels:", y_train.shape)

print("Validation embeddings:", X_val.shape)
print("Validation labels:", y_val.shape)

print("Test embeddings:", X_test.shape)
print("Test labels:", y_test.shape)


# ==================================================
# CREATE DATALOADERS
# ==================================================

train_dataset = TensorDataset(
    X_train,
    y_train
)

val_dataset = TensorDataset(
    X_val,
    y_val
)

test_dataset = TensorDataset(
    X_test,
    y_test
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==================================================
# LINEAR MULTI-LABEL CLASSIFIER
# ==================================================

class MusicTagClassifier(nn.Module):

    def __init__(
        self,
        input_size=768,
        num_labels=30
    ):

        super().__init__()

        self.classifier = nn.Linear(
            input_size,
            num_labels
        )


    def forward(self, x):

        return self.classifier(x)


model = MusicTagClassifier().to(DEVICE)


print("\nClassifier architecture:")
print(model)


# ==================================================
# CLASS IMBALANCE HANDLING
# ==================================================

positive_counts = y_train.sum(dim=0)

negative_counts = (
    y_train.shape[0] - positive_counts
)

pos_weight = (
    negative_counts /
    (positive_counts + 1e-8)
)

pos_weight = pos_weight.to(DEVICE)


print("\nPositive examples per label:")
print(positive_counts.int())


# ==================================================
# LOSS + OPTIMIZER
# ==================================================

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate(data_loader):

    model.eval()

    total_loss = 0.0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for embeddings, labels in data_loader:

            embeddings = embeddings.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(embeddings)

            loss = criterion(
                logits,
                labels
            )

            total_loss += (
                loss.item()
                * embeddings.size(0)
            )

            probabilities = torch.sigmoid(
                logits
            )

            predictions = (
                probabilities >= THRESHOLD
            ).int()

            all_labels.append(
                labels.cpu()
            )

            all_predictions.append(
                predictions.cpu()
            )


    all_labels = torch.cat(
        all_labels,
        dim=0
    ).numpy()

    all_predictions = torch.cat(
        all_predictions,
        dim=0
    ).numpy()


    average_loss = (
        total_loss /
        len(data_loader.dataset)
    )


    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    micro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="micro",
        zero_division=0
    )


    return (
        average_loss,
        macro_f1,
        micro_f1
    )


# ==================================================
# TRAINING LOOP
# ==================================================

history = []

best_macro_f1 = -1.0


print("\nStarting classifier training...\n")


for epoch in range(1, EPOCHS + 1):

    model.train()

    total_train_loss = 0.0


    for embeddings, labels in train_loader:

        embeddings = embeddings.to(DEVICE)
        labels = labels.to(DEVICE)


        # Remove old gradients
        optimizer.zero_grad()


        # Forward pass
        logits = model(embeddings)


        # Calculate loss
        loss = criterion(
            logits,
            labels
        )


        # Backpropagation
        loss.backward()


        # Update classifier weights
        optimizer.step()


        total_train_loss += (
            loss.item()
            * embeddings.size(0)
        )


    train_loss = (
        total_train_loss /
        len(train_loader.dataset)
    )


    val_loss, macro_f1, micro_f1 = evaluate(
        val_loader
    )


    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Macro-F1: {macro_f1:.4f} | "
        f"Micro-F1: {micro_f1:.4f}"
    )


    history.append(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1
        }
    )


    # Save model with best validation Macro-F1
    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1

        torch.save(
            model.state_dict(),
            "results/task1/task1_best_classifier.pt"
        )


# ==================================================
# SAVE TRAINING HISTORY
# ==================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    "results/task1/task1_training_history.csv",
    index=False
)


# ==================================================
# LOAD BEST MODEL
# ==================================================

model.load_state_dict(
    torch.load(
        "results/task1/task1_best_classifier.pt",
        map_location=DEVICE
    )
)


# ==================================================
# FINAL TEST EVALUATION
# ==================================================

test_loss, test_macro_f1, test_micro_f1 = evaluate(
    test_loader
)


print("\n======================================")
print("FINAL TEST RESULTS")
print("======================================")

print(
    f"Test Loss:     {test_loss:.4f}"
)

print(
    f"Test Macro-F1: {test_macro_f1:.4f}"
)

print(
    f"Test Micro-F1: {test_micro_f1:.4f}"
)


# ==================================================
# SAVE FINAL METRICS
# ==================================================

final_results = {

    "model": "distilbert-base-uncased",

    "bert_mode": "frozen",

    "classification_head": "linear",

    "number_of_labels": 30,

    "threshold": THRESHOLD,

    "epochs": EPOCHS,

    "batch_size": BATCH_SIZE,

    "learning_rate": LEARNING_RATE,

    "test_loss": test_loss,

    "test_macro_f1": test_macro_f1,

    "test_micro_f1": test_micro_f1
}


with open(
    "results/task1/task1_metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        final_results,
        f,
        indent=4
    )


# ==================================================
# F1 CURVE
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history_df["epoch"],
    history_df["macro_f1"],
    marker="o",
    label="Macro-F1"
)

plt.plot(
    history_df["epoch"],
    history_df["micro_f1"],
    marker="o",
    label="Micro-F1"
)

plt.xlabel("Epoch")
plt.ylabel("F1 Score")

plt.title(
    "Task 1: Validation F1 vs Training Epoch"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/task1/task1_f1_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# LOSS CURVE
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history_df["epoch"],
    history_df["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    history_df["epoch"],
    history_df["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Task 1: Training and Validation Loss"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/task1/task1_loss_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# FINISHED
# ==================================================

print("\nSaved files:")

print(
    "results/task1/task1_best_classifier.pt"
)

print(
    "results/task1/task1_training_history.csv"
)

print(
    "results/task1/task1_metrics.json"
)

print(
    "results/task1/task1_f1_curve.png"
)

print(
    "results/task1/task1_loss_curve.png"
)

print("\nTASK 1 FROZEN-BERT BASELINE FINISHED!")
