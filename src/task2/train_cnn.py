import os
import json
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from cnn_baseline import (
    MelDataset,
    MelCNN
)


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 32
EPOCHS = 30

LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

PATIENCE = 6

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)

print("Using device:", DEVICE)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# PATHS
# ============================================================

CNN_ROOT = (
    "data/task2/processed/cnn"
)

TRAIN_MEL_DIR = os.path.join(
    CNN_ROOT,
    "train"
)

VAL_MEL_DIR = os.path.join(
    CNN_ROOT,
    "val"
)

TEST_MEL_DIR = os.path.join(
    CNN_ROOT,
    "test"
)

RESULT_DIR = (
    "results/task2/cnn"
)

MODEL_DIR = (
    "results/task2/cnn/models"
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# LOAD MANIFEST FILES
# ============================================================

train_manifest = pd.read_csv(
    os.path.join(
        CNN_ROOT,
        "train_mel_manifest.csv"
    )
)

val_manifest = pd.read_csv(
    os.path.join(
        CNN_ROOT,
        "val_mel_manifest.csv"
    )
)

test_manifest = pd.read_csv(
    os.path.join(
        CNN_ROOT,
        "test_mel_manifest.csv"
    )
)

print("\nManifest sizes:")
print("Train:", len(train_manifest))
print("Validation:", len(val_manifest))
print("Test:", len(test_manifest))


# ============================================================
# DATASETS
#
# MelDataset is defined in cnn_baseline.py
# ============================================================

train_dataset = MelDataset(
    train_manifest,
    TRAIN_MEL_DIR
)

val_dataset = MelDataset(
    val_manifest,
    VAL_MEL_DIR
)

test_dataset = MelDataset(
    test_manifest,
    TEST_MEL_DIR
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)


# ============================================================
# CNN MODEL
#
# MelCNN is defined in cnn_baseline.py
# ============================================================

model = MelCNN().to(
    DEVICE
)


print("\nCNN model:")
print(model)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_cnn(loader):

    model.eval()

    total_loss = 0.0

    all_true = []
    all_pred = []


    with torch.no_grad():

        for x, y in loader:

            x = x.to(
                DEVICE,
                non_blocking=True
            )

            y = y.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(x)

            loss = criterion(
                logits,
                y
            )

            total_loss += (
                loss.item()
                * x.size(0)
            )

            predictions = logits.argmax(
                dim=1
            )

            all_true.extend(
                y.cpu().numpy()
            )

            all_pred.extend(
                predictions.cpu().numpy()
            )


    avg_loss = (
        total_loss
        / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_true,
        all_pred
    )

    macro_f1 = f1_score(
        all_true,
        all_pred,
        average="macro",
        zero_division=0
    )

    micro_f1 = f1_score(
        all_true,
        all_pred,
        average="micro",
        zero_division=0
    )


    return (
        avg_loss,
        accuracy,
        macro_f1,
        micro_f1
    )


# ============================================================
# TRAINING
# ============================================================

history = []

best_macro_f1 = -1.0

epochs_without_improvement = 0


print("\n====================================")
print("STARTING CNN TRAINING")
print("====================================\n")


for epoch in range(
    1,
    EPOCHS + 1
):

    model.train()

    total_train_loss = 0.0


    for x, y in train_loader:

        x = x.to(
            DEVICE,
            non_blocking=True
        )

        y = y.to(
            DEVICE,
            non_blocking=True
        )


        optimizer.zero_grad()


        logits = model(x)


        loss = criterion(
            logits,
            y
        )


        loss.backward()

        optimizer.step()


        total_train_loss += (
            loss.item()
            * x.size(0)
        )


    train_loss = (
        total_train_loss
        / len(train_loader.dataset)
    )


    (
        val_loss,
        val_accuracy,
        val_macro_f1,
        val_micro_f1
    ) = evaluate_cnn(
        val_loader
    )


    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Acc: {val_accuracy:.4f} | "
        f"Macro-F1: {val_macro_f1:.4f} | "
        f"Micro-F1: {val_micro_f1:.4f}"
    )


    history.append(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
            "val_micro_f1": val_micro_f1
        }
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = (
            val_macro_f1
        )

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            os.path.join(
                MODEL_DIR,
                "cnn_best.pt"
            )
        )

    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            f"\nEarly stopping at "
            f"epoch {epoch}."
        )

        break


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "cnn_training_history.csv"
    ),
    index=False
)


# ============================================================
# LOAD BEST CNN
# ============================================================

model.load_state_dict(
    torch.load(
        os.path.join(
            MODEL_DIR,
            "cnn_best.pt"
        ),
        map_location=DEVICE
    )
)


# ============================================================
# FINAL TEST
# ============================================================

(
    test_loss,
    test_accuracy,
    test_macro_f1,
    test_micro_f1
) = evaluate_cnn(
    test_loader
)


print("\n====================================")
print("CNN FINAL TEST RESULTS")
print("====================================")

print(
    f"Test Loss:     {test_loss:.4f}"
)

print(
    f"Test Accuracy: {test_accuracy:.4f}"
)

print(
    f"Test Macro-F1: {test_macro_f1:.4f}"
)

print(
    f"Test Micro-F1: {test_micro_f1:.4f}"
)


# ============================================================
# SAVE METRICS
# ============================================================

cnn_metrics = {

    "model":
        "CNN_logmel",

    "dataset":
        "GTZAN",

    "n_mels":
        128,

    "time_frames":
        256,

    "batch_size":
        BATCH_SIZE,

    "learning_rate":
        LEARNING_RATE,

    "best_validation_macro_f1":
        best_macro_f1,

    "test_loss":
        test_loss,

    "test_accuracy":
        test_accuracy,

    "test_macro_f1":
        test_macro_f1,

    "test_micro_f1":
        test_micro_f1
}


with open(
    os.path.join(
        RESULT_DIR,
        "cnn_metrics.json"
    ),
    "w"
) as f:

    json.dump(
        cnn_metrics,
        f,
        indent=4
    )


print("\nSaved:")

print(
    os.path.join(
        MODEL_DIR,
        "cnn_best.pt"
    )
)

print(
    os.path.join(
        RESULT_DIR,
        "cnn_training_history.csv"
    )
)

print(
    os.path.join(
        RESULT_DIR,
        "cnn_metrics.json"
    )
)