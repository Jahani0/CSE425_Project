import os
import copy
import json
import numpy as np
import pandas as pd
import torch

from torch import nn

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from torch_geometric.loader import DataLoader

from gnn_model import GraphSAGEGenreClassifier


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 8

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)

print("Using device:", DEVICE)


# ============================================================
# PATHS
# ============================================================

TRAIN_GRAPH_DIR = (
    "data/task2/processed/graphs/train"
)

VAL_GRAPH_DIR = (
    "data/task2/processed/graphs/val"
)

TEST_GRAPH_DIR = (
    "data/task2/processed/graphs/test"
)

RESULT_DIR = (
    "results/task2/graphsage"
)

MODEL_DIR = (
    "results/task2/graphsage/models"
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
# LOAD GRAPH FILES
# ============================================================

def load_graphs(folder):

    graph_files = sorted(
        [
            f
            for f in os.listdir(folder)
            if f.endswith(".pt")
        ]
    )

    graphs = []

    for filename in graph_files:

        path = os.path.join(
            folder,
            filename
        )

        graph = torch.load(
            path,
            weights_only=False
        )

        graphs.append(graph)

    return graphs


print("\nLoading graphs...")

train_graphs = load_graphs(
    TRAIN_GRAPH_DIR
)

val_graphs = load_graphs(
    VAL_GRAPH_DIR
)

test_graphs = load_graphs(
    TEST_GRAPH_DIR
)


print("Train:", len(train_graphs))
print("Validation:", len(val_graphs))
print("Test:", len(test_graphs))


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_graphs,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# GRAPHSAGE MODEL
#
# Model architecture is defined in:
# gnn_model.py
# ============================================================

model = GraphSAGEGenreClassifier().to(
    DEVICE
)


print("\nModel:")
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
#
# Used during training for validation and later for final test.
# Same evaluation logic as the notebook.
# ============================================================

def evaluate(loader):

    model.eval()

    total_loss = 0.0

    all_true = []
    all_pred = []


    with torch.no_grad():

        for batch in loader:

            batch = batch.to(
                DEVICE
            )

            logits = model(
                batch.x,
                batch.edge_index,
                batch.batch
            )

            loss = criterion(
                logits,
                batch.y
            )

            total_loss += (
                loss.item()
                * batch.num_graphs
            )

            predictions = logits.argmax(
                dim=1
            )

            all_true.extend(
                batch.y.cpu().numpy()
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

best_val_macro_f1 = -1.0
best_model_state = None

epochs_without_improvement = 0


print("\n====================================")
print("STARTING GRAPHSAGE TRAINING")
print("====================================\n")


for epoch in range(
    1,
    EPOCHS + 1
):

    model.train()

    total_train_loss = 0.0


    for batch in train_loader:

        batch = batch.to(
            DEVICE
        )

        optimizer.zero_grad()


        logits = model(
            batch.x,
            batch.edge_index,
            batch.batch
        )


        loss = criterion(
            logits,
            batch.y
        )


        loss.backward()

        optimizer.step()


        total_train_loss += (
            loss.item()
            * batch.num_graphs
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
    ) = evaluate(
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
    # SAVE BEST VALIDATION MODEL
    # --------------------------------------------------------

    if val_macro_f1 > best_val_macro_f1:

        best_val_macro_f1 = (
            val_macro_f1
        )

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

        torch.save(
            best_model_state,
            os.path.join(
                MODEL_DIR,
                "graphsage_best.pt"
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
# SAVE HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "graphsage_training_history.csv"
    ),
    index=False
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        os.path.join(
            MODEL_DIR,
            "graphsage_best.pt"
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
) = evaluate(
    test_loader
)


print("\n====================================")
print("GRAPHSAGE FINAL TEST RESULTS")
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

metrics = {

    "model":
        "GraphSAGE",

    "dataset":
        "GTZAN",

    "num_classes":
        10,

    "node_feature_dimension":
        32,

    "hidden_dimension":
        64,

    "batch_size":
        BATCH_SIZE,

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "best_validation_macro_f1":
        best_val_macro_f1,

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
        "graphsage_metrics.json"
    ),
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


print("\nSaved:")

print(
    os.path.join(
        MODEL_DIR,
        "graphsage_best.pt"
    )
)

print(
    os.path.join(
        RESULT_DIR,
        "graphsage_training_history.csv"
    )
)

print(
    os.path.join(
        RESULT_DIR,
        "graphsage_metrics.json"
    )
)