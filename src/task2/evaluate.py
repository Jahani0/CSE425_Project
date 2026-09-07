import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader as TorchDataLoader

from torch_geometric.loader import (
    DataLoader as GraphDataLoader
)

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from gnn_model import (
    GraphSAGEGenreClassifier
)

from cnn_baseline import (
    MelDataset,
    MelCNN
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using device:",
    DEVICE
)


# ============================================================
# GENRE NAMES
# ============================================================

genre_names = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock"
]


# ============================================================
# PATHS
# ============================================================

GRAPHSAGE_RESULT_DIR = (
    "results/task2/graphsage"
)

GRAPHSAGE_MODEL_PATH = (
    "results/task2/graphsage/models/"
    "graphsage_best.pt"
)

TEST_GRAPH_DIR = (
    "data/task2/processed/graphs/test"
)


CNN_ROOT = (
    "data/task2/processed/cnn"
)

CNN_RESULT_DIR = (
    "results/task2/cnn"
)

CNN_MODEL_PATH = (
    "results/task2/cnn/models/"
    "cnn_best.pt"
)

CNN_TEST_DIR = os.path.join(
    CNN_ROOT,
    "test"
)


os.makedirs(
    GRAPHSAGE_RESULT_DIR,
    exist_ok=True
)

os.makedirs(
    CNN_RESULT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD GRAPH FILES
# ============================================================

def load_graphs(folder):

    graph_files = sorted(
        [
            filename
            for filename in os.listdir(folder)
            if filename.endswith(".pt")
        ]
    )

    graphs = []

    for filename in graph_files:

        graph = torch.load(
            os.path.join(
                folder,
                filename
            ),
            weights_only=False
        )

        graphs.append(
            graph
        )

    return graphs


# ============================================================
# 1. GRAPHSAGE EVALUATION
# ============================================================

def evaluate_graphsage():

    print(
        "\n===================================="
    )

    print(
        "GRAPHSAGE EVALUATION"
    )

    print(
        "===================================="
    )


    # ========================================================
    # LOAD TRAINING HISTORY
    # ========================================================

    history_df = pd.read_csv(
        os.path.join(
            GRAPHSAGE_RESULT_DIR,
            "graphsage_training_history.csv"
        )
    )


    # ========================================================
    # GRAPHSAGE LOSS CURVE
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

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

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.title(
        "GraphSAGE Training and Validation Loss"
    )

    plt.legend()

    plt.grid(
        True
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            GRAPHSAGE_RESULT_DIR,
            "graphsage_loss_curve.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # GRAPHSAGE F1 CURVE
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_macro_f1"],
        marker="o",
        label="Validation Macro-F1"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_micro_f1"],
        marker="o",
        label="Validation Micro-F1"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "F1 Score"
    )

    plt.title(
        "GraphSAGE Validation F1 vs Epoch"
    )

    plt.legend()

    plt.grid(
        True
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            GRAPHSAGE_RESULT_DIR,
            "graphsage_f1_curve.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # LOAD TEST GRAPHS
    # ========================================================

    test_graphs = load_graphs(
        TEST_GRAPH_DIR
    )


    test_loader = GraphDataLoader(
        test_graphs,
        batch_size=32,
        shuffle=False
    )


    # ========================================================
    # LOAD BEST GRAPHSAGE MODEL
    # ========================================================

    model = GraphSAGEGenreClassifier().to(
        DEVICE
    )


    model.load_state_dict(
        torch.load(
            GRAPHSAGE_MODEL_PATH,
            map_location=DEVICE
        )
    )


    model.eval()


    # ========================================================
    # GET TEST PREDICTIONS
    # ========================================================

    all_true = []
    all_pred = []


    with torch.no_grad():

        for batch in test_loader:

            batch = batch.to(
                DEVICE
            )


            logits = model(
                batch.x,
                batch.edge_index,
                batch.batch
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


    all_true = np.array(
        all_true
    )

    all_pred = np.array(
        all_pred
    )


    # ========================================================
    # GRAPHSAGE CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        all_true,
        all_pred
    )


    fig, ax = plt.subplots(
        figsize=(10, 9)
    )


    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=genre_names
    )


    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )


    plt.title(
        "GraphSAGE Confusion Matrix - GTZAN"
    )

    plt.tight_layout()


    plt.savefig(
        os.path.join(
            GRAPHSAGE_RESULT_DIR,
            "graphsage_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # GRAPHSAGE CLASSIFICATION REPORT
    # ========================================================

    report = classification_report(
        all_true,
        all_pred,
        target_names=genre_names,
        output_dict=True,
        zero_division=0
    )


    report_df = (
        pd.DataFrame(
            report
        )
        .transpose()
    )


    report_df.to_csv(
        os.path.join(
            GRAPHSAGE_RESULT_DIR,
            "graphsage_classification_report.csv"
        )
    )


    print(
        "\nGraphSAGE per-class "
        "classification report:"
    )

    print(
        report_df.round(4)
    )


    print(
        "\nSaved:"
    )

    print(
        "graphsage_loss_curve.png"
    )

    print(
        "graphsage_f1_curve.png"
    )

    print(
        "graphsage_confusion_matrix.png"
    )

    print(
        "graphsage_classification_report.csv"
    )


# ============================================================
# 2. CNN EVALUATION
# ============================================================

def evaluate_cnn():

    print(
        "\n===================================="
    )

    print(
        "CNN EVALUATION"
    )

    print(
        "===================================="
    )


    # ========================================================
    # LOAD CNN TRAINING HISTORY
    # ========================================================

    history_df = pd.read_csv(
        os.path.join(
            CNN_RESULT_DIR,
            "cnn_training_history.csv"
        )
    )


    # ========================================================
    # CNN LOSS CURVE
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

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

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.title(
        "CNN Training and Validation Loss"
    )

    plt.legend()

    plt.grid(
        True
    )

    plt.tight_layout()


    plt.savefig(
        os.path.join(
            CNN_RESULT_DIR,
            "cnn_loss_curve.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # CNN F1 CURVE
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_macro_f1"],
        marker="o",
        label="Validation Macro-F1"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_micro_f1"],
        marker="o",
        label="Validation Micro-F1"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "F1 Score"
    )

    plt.title(
        "CNN Validation F1 vs Epoch"
    )

    plt.legend()

    plt.grid(
        True
    )

    plt.tight_layout()


    plt.savefig(
        os.path.join(
            CNN_RESULT_DIR,
            "cnn_f1_curve.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # LOAD CNN TEST MANIFEST
    # ========================================================

    test_manifest = pd.read_csv(
        os.path.join(
            CNN_ROOT,
            "test_mel_manifest.csv"
        )
    )


    test_dataset = MelDataset(
        test_manifest,
        CNN_TEST_DIR
    )


    test_loader = TorchDataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )


    # ========================================================
    # LOAD BEST CNN MODEL
    # ========================================================

    model = MelCNN().to(
        DEVICE
    )


    model.load_state_dict(
        torch.load(
            CNN_MODEL_PATH,
            map_location=DEVICE
        )
    )


    model.eval()


    # ========================================================
    # CNN TEST PREDICTIONS
    # ========================================================

    cnn_true = []
    cnn_pred = []


    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(
                DEVICE,
                non_blocking=True
            )

            y = y.to(
                DEVICE,
                non_blocking=True
            )


            logits = model(x)


            predictions = logits.argmax(
                dim=1
            )


            cnn_true.extend(
                y.cpu().numpy()
            )

            cnn_pred.extend(
                predictions.cpu().numpy()
            )


    cnn_true = np.array(
        cnn_true
    )

    cnn_pred = np.array(
        cnn_pred
    )


    # ========================================================
    # CNN CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        cnn_true,
        cnn_pred
    )


    fig, ax = plt.subplots(
        figsize=(10, 9)
    )


    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=genre_names
    )


    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )


    plt.title(
        "CNN Confusion Matrix - GTZAN"
    )

    plt.tight_layout()


    plt.savefig(
        os.path.join(
            CNN_RESULT_DIR,
            "cnn_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # CNN CLASSIFICATION REPORT
    # ========================================================

    report = classification_report(
        cnn_true,
        cnn_pred,
        target_names=genre_names,
        output_dict=True,
        zero_division=0
    )


    report_df = (
        pd.DataFrame(
            report
        )
        .transpose()
    )


    report_df.to_csv(
        os.path.join(
            CNN_RESULT_DIR,
            "cnn_classification_report.csv"
        )
    )


    print(
        "\nCNN per-class report:"
    )

    print(
        report_df.round(4)
    )


    print(
        "\nSaved:"
    )

    print(
        "cnn_loss_curve.png"
    )

    print(
        "cnn_f1_curve.png"
    )

    print(
        "cnn_confusion_matrix.png"
    )

    print(
        "cnn_classification_report.csv"
    )


# ============================================================
# 3. GRAPHSAGE VS CNN COMPARISON
#
# Same final comparison values used in the V4 notebook.
# ============================================================

def compare_models():

    comparison = pd.DataFrame(
        [
            {
                "Model":
                    "GraphSAGE",

                "Accuracy":
                    0.5800,

                "Macro-F1":
                    0.5713,

                "Micro-F1":
                    0.5800
            },

            {
                "Model":
                    "CNN Log-Mel",

                "Accuracy":
                    0.6333,

                "Macro-F1":
                    0.6205,

                "Micro-F1":
                    0.6333
            }
        ]
    )


    comparison.to_csv(
        os.path.join(
            CNN_RESULT_DIR,
            "task2_model_comparison.csv"
        ),
        index=False
    )


    print(
        "\n===================================="
    )

    print(
        "TASK 2 MODEL COMPARISON"
    )

    print(
        "===================================="
    )


    print(
        comparison.to_string(
            index=False
        )
    )


    # ========================================================
    # COMPARISON BAR CHART
    # ========================================================

    comparison_plot = (
        comparison
        .set_index("Model")
    )


    ax = comparison_plot.plot(
        kind="bar",
        figsize=(9, 6)
    )


    plt.ylabel(
        "Score"
    )

    plt.ylim(
        0,
        1
    )


    plt.title(
        "Task 2: GraphSAGE vs CNN on GTZAN"
    )


    plt.xticks(
        rotation=0
    )


    plt.legend(
        loc="lower right"
    )


    plt.grid(
        axis="y",
        alpha=0.3
    )


    plt.tight_layout()


    plt.savefig(
        os.path.join(
            CNN_RESULT_DIR,
            "task2_model_comparison.png"
        ),
        dpi=300
    )

    plt.close()


    print(
        "\nSaved:"
    )

    print(
        "task2_model_comparison.csv"
    )

    print(
        "task2_model_comparison.png"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    evaluate_graphsage()

    evaluate_cnn()

    compare_models()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()