import json
import random
import sys
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    average_precision_score,
    f1_score,
)

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path("/kaggle/working/CSE425_Project")

sys.path.insert(
    0,
    str(REPO_DIR / "src/task3")
)

from fusion_model import (
    BERTOnlyClassifier,
    GNNOnlyClassifier,
    EarlyConcatClassifier,
)


ENCODER_CACHE_PATH = (
    REPO_DIR
    / "data/task3/processed/task3_encoder_cache.npz"
)

GRAPH_CACHE_PATH = (
    REPO_DIR
    / "data/task3/processed/task3_graph_cache.npz"
)

LABEL_CONFIG_PATH = (
    REPO_DIR
    / "data/task3/task3_label_config.json"
)

RESULTS_DIR = (
    REPO_DIR
    / "results/task3/cached_ablations"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Configuration
# ============================================================

SEED = 42

BATCH_SIZE = 512

MAX_EPOCHS = 30

PATIENCE = 6

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

DROPOUT = 0.30

# Tune one GLOBAL probability threshold on validation data.
# The same threshold is then frozen for the test set.

THRESHOLD_GRID = np.arange(
    0.05,
    0.951,
    0.05
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Metrics
# ============================================================

def compute_auc_pr(
    y_true,
    probabilities,
):

    per_label_ap = []

    for column in range(
        y_true.shape[1]
    ):

        target = y_true[:, column]

        # Average precision is undefined if a split
        # contains only one target class.
        if np.unique(target).size < 2:
            per_label_ap.append(np.nan)
            continue

        ap = average_precision_score(
            target,
            probabilities[:, column]
        )

        per_label_ap.append(
            float(ap)
        )

    mean_auc_pr = float(
        np.nanmean(per_label_ap)
    )

    return (
        mean_auc_pr,
        per_label_ap,
    )


def tune_threshold(
    y_true,
    probabilities,
):

    best_threshold = 0.50
    best_macro_f1 = -1.0

    for threshold in THRESHOLD_GRID:

        predictions = (
            probabilities >= threshold
        ).astype(np.int32)

        score = f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )

        if score > best_macro_f1:

            best_macro_f1 = float(score)
            best_threshold = float(threshold)

    return (
        best_threshold,
        best_macro_f1,
    )


def classification_metrics(
    y_true,
    probabilities,
    threshold,
):

    predictions = (
        probabilities >= threshold
    ).astype(np.int32)

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    micro_f1 = f1_score(
        y_true,
        predictions,
        average="micro",
        zero_division=0
    )

    mean_auc_pr, per_label_ap = (
        compute_auc_pr(
            y_true,
            probabilities
        )
    )

    return {
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "mean_auc_pr": float(mean_auc_pr),
        "per_label_auc_pr":
            per_label_ap,
    }


# ============================================================
# Prediction helper
# ============================================================

def predict_probabilities(
    model,
    loader,
    device,
    mode,
):

    model.eval()

    all_probabilities = []
    all_targets = []

    with torch.no_grad():

        for batch in loader:

            if mode == "bert":

                bert_x, targets = batch

                logits = model(
                    bert_x.to(device)
                )

            elif mode == "gnn":

                gnn_x, targets = batch

                logits = model(
                    gnn_x.to(device)
                )

            elif mode == "early_concat":

                bert_x, gnn_x, targets = batch

                logits = model(
                    gnn_x.to(device),
                    bert_x.to(device)
                )

            else:

                raise ValueError(
                    f"Unknown mode: {mode}"
                )

            probabilities = torch.sigmoid(
                logits
            )

            all_probabilities.append(
                probabilities
                .cpu()
                .numpy()
            )

            all_targets.append(
                targets
                .cpu()
                .numpy()
            )

    return (
        np.concatenate(
            all_probabilities,
            axis=0
        ),
        np.concatenate(
            all_targets,
            axis=0
        ),
    )


# ============================================================
# Training
# ============================================================

def train_one_model(
    model_name,
    mode,
    model,
    train_loader,
    val_loader,
    test_loader,
    pos_weight,
    target_tags,
    device,
):

    print("\n")
    print("=" * 70)
    print("TRAINING:", model_name)
    print("=" * 70)

    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    history = []

    best_state = None
    best_val_macro_f1 = -1.0
    best_threshold = 0.50
    best_epoch = 0

    epochs_without_improvement = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        model.train()

        running_loss = 0.0
        examples_seen = 0

        for batch in train_loader:

            optimizer.zero_grad(
                set_to_none=True
            )

            if mode == "bert":

                bert_x, targets = batch

                bert_x = bert_x.to(device)
                targets = targets.to(device)

                logits = model(
                    bert_x
                )

            elif mode == "gnn":

                gnn_x, targets = batch

                gnn_x = gnn_x.to(device)
                targets = targets.to(device)

                logits = model(
                    gnn_x
                )

            elif mode == "early_concat":

                bert_x, gnn_x, targets = batch

                bert_x = bert_x.to(device)
                gnn_x = gnn_x.to(device)
                targets = targets.to(device)

                logits = model(
                    gnn_x,
                    bert_x
                )

            else:

                raise ValueError(
                    f"Unknown mode: {mode}"
                )

            loss = criterion(
                logits,
                targets
            )

            loss.backward()

            optimizer.step()

            batch_size = targets.shape[0]

            running_loss += (
                loss.item()
                * batch_size
            )

            examples_seen += (
                batch_size
            )

        train_loss = (
            running_loss
            / examples_seen
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_probabilities, val_targets = (
            predict_probabilities(
                model,
                val_loader,
                device,
                mode
            )
        )

        threshold, val_macro_f1 = (
            tune_threshold(
                val_targets,
                val_probabilities
            )
        )

        val_metrics = (
            classification_metrics(
                val_targets,
                val_probabilities,
                threshold
            )
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss":
                    train_loss,
                "val_macro_f1":
                    val_metrics[
                        "macro_f1"
                    ],
                "val_micro_f1":
                    val_metrics[
                        "micro_f1"
                    ],
                "val_auc_pr":
                    val_metrics[
                        "mean_auc_pr"
                    ],
                "threshold":
                    threshold,
            }
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {train_loss:.4f} | "
            f"Val Macro-F1 "
            f"{val_metrics['macro_f1']:.4f} | "
            f"Val AUC-PR "
            f"{val_metrics['mean_auc_pr']:.4f} | "
            f"Threshold {threshold:.2f}"
        )

        # ----------------------------------------------------
        # Early stopping on validation Macro-F1
        # ----------------------------------------------------

        if (
            val_macro_f1
            > best_val_macro_f1
            + 1e-6
        ):

            best_val_macro_f1 = (
                val_macro_f1
            )

            best_threshold = (
                threshold
            )

            best_epoch = epoch

            best_state = deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print(
                "Early stopping."
            )
            break

    # ========================================================
    # Restore best validation model
    # ========================================================

    model.load_state_dict(
        best_state
    )

    # ========================================================
    # Final validation metrics
    # ========================================================

    val_probabilities, val_targets = (
        predict_probabilities(
            model,
            val_loader,
            device,
            mode
        )
    )

    val_metrics = (
        classification_metrics(
            val_targets,
            val_probabilities,
            best_threshold
        )
    )

    # ========================================================
    # Final TEST evaluation
    #
    # IMPORTANT:
    # Test threshold is NEVER retuned.
    # Use validation-selected threshold.
    # ========================================================

    test_probabilities, test_targets = (
        predict_probabilities(
            model,
            test_loader,
            device,
            mode
        )
    )

    test_metrics = (
        classification_metrics(
            test_targets,
            test_probabilities,
            best_threshold
        )
    )

    # ========================================================
    # Per-label results
    # ========================================================

    test_predictions = (
        test_probabilities
        >= best_threshold
    ).astype(np.int32)

    per_label_rows = []

    for index, tag in enumerate(
        target_tags
    ):

        per_label_f1 = f1_score(
            test_targets[:, index],
            test_predictions[:, index],
            zero_division=0
        )

        per_label_rows.append(
            {
                "tag": tag,
                "f1":
                    float(per_label_f1),
                "auc_pr":
                    float(
                        test_metrics[
                            "per_label_auc_pr"
                        ][index]
                    ),
                "test_positives":
                    int(
                        test_targets[
                            :, index
                        ].sum()
                    ),
            }
        )

    # ========================================================
    # Save outputs
    # ========================================================

    model_dir = (
        RESULTS_DIR
        / model_name
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        model_dir
        / "best_model.pt"
    )

    torch.save(
        best_state,
        checkpoint_path
    )

    pd.DataFrame(
        history
    ).to_csv(
        model_dir
        / "training_history.csv",
        index=False
    )

    pd.DataFrame(
        per_label_rows
    ).to_csv(
        model_dir
        / "test_per_label_metrics.csv",
        index=False
    )

    summary = {
        "model": model_name,
        "best_epoch":
            int(best_epoch),
        "validation_threshold":
            float(best_threshold),
        "validation":
            {
                "macro_f1":
                    val_metrics[
                        "macro_f1"
                    ],
                "micro_f1":
                    val_metrics[
                        "micro_f1"
                    ],
                "mean_auc_pr":
                    val_metrics[
                        "mean_auc_pr"
                    ],
            },
        "test":
            {
                "macro_f1":
                    test_metrics[
                        "macro_f1"
                    ],
                "micro_f1":
                    test_metrics[
                        "micro_f1"
                    ],
                "mean_auc_pr":
                    test_metrics[
                        "mean_auc_pr"
                    ],
            }
    }

    with open(
        model_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # F1 / loss curve
    # --------------------------------------------------------

    history_df = pd.DataFrame(
        history
    )

    plt.figure(
        figsize=(7, 4)
    )

    plt.plot(
        history_df["epoch"],
        history_df[
            "val_macro_f1"
        ],
        marker="o",
        label="Validation Macro-F1"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Macro-F1")
    plt.title(
        f"{model_name}: Validation Macro-F1"
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        model_dir
        / "val_macro_f1_curve.png",
        dpi=160
    )

    plt.close()

    # --------------------------------------------------------
    # Loss curve
    # --------------------------------------------------------

    plt.figure(
        figsize=(7, 4)
    )

    plt.plot(
        history_df["epoch"],
        history_df[
            "train_loss"
        ],
        marker="o"
    )

    plt.xlabel("Epoch")
    plt.ylabel("BCE loss")
    plt.title(
        f"{model_name}: Training loss"
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        model_dir
        / "training_loss_curve.png",
        dpi=160
    )

    plt.close()

    print("\nBEST RESULT")
    print("-----------")

    print(
        "Best epoch:",
        best_epoch
    )

    print(
        "Validation threshold:",
        round(
            best_threshold,
            2
        )
    )

    print(
        "Test Macro-F1:",
        round(
            test_metrics[
                "macro_f1"
            ],
            6
        )
    )

    print(
        "Test Micro-F1:",
        round(
            test_metrics[
                "micro_f1"
            ],
            6
        )
    )

    print(
        "Test mean AUC-PR:",
        round(
            test_metrics[
                "mean_auc_pr"
            ],
            6
        )
    )

    return summary


# ============================================================
# Main
# ============================================================

def main():

    set_seed()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # ========================================================
    # Load caches
    # ========================================================

    encoder_cache = np.load(
        ENCODER_CACHE_PATH
    )

    graph_cache = np.load(
        GRAPH_CACHE_PATH
    )

    bert_cls = (
        encoder_cache[
            "bert_cls"
        ]
        .astype(np.float32)
    )

    gnn_embedding = (
        encoder_cache[
            "gnn_embedding"
        ]
        .astype(np.float32)
    )

    labels = (
        graph_cache["y"]
        .astype(np.float32)
    )

    train_idx = (
        graph_cache[
            "train_idx"
        ]
    )

    val_idx = (
        graph_cache[
            "val_idx"
        ]
    )

    test_idx = (
        graph_cache[
            "test_idx"
        ]
    )

    with open(
        LABEL_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        label_config = json.load(
            file
        )

    target_tags = (
        label_config[
            "target_tags"
        ]
    )

    print(
        "BERT cache:",
        bert_cls.shape
    )

    print(
        "GNN cache:",
        gnn_embedding.shape
    )

    print(
        "Labels:",
        labels.shape
    )

    print(
        "Splits:",
        len(train_idx),
        len(val_idx),
        len(test_idx)
    )

    # ========================================================
    # Training-only class imbalance weights
    # ========================================================

    train_labels = (
        labels[train_idx]
    )

    positives = (
        train_labels.sum(
            axis=0
        )
    )

    negatives = (
        len(train_labels)
        - positives
    )

    pos_weight_np = (
        negatives
        / np.maximum(
            positives,
            1.0
        )
    )

    # Prevent rare labels from producing extremely
    # large gradients.

    pos_weight_np = np.clip(
        pos_weight_np,
        1.0,
        20.0
    )

    pos_weight = torch.tensor(
        pos_weight_np,
        dtype=torch.float32
    )

    print(
        "\nPos-weight range:",
        round(
            float(
                pos_weight_np.min()
            ),
            3
        ),
        "to",
        round(
            float(
                pos_weight_np.max()
            ),
            3
        )
    )

    # ========================================================
    # Convert to tensors once
    # ========================================================

    bert_tensor = torch.tensor(
        bert_cls,
        dtype=torch.float32
    )

    gnn_tensor = torch.tensor(
        gnn_embedding,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        labels,
        dtype=torch.float32
    )

    # ========================================================
    # Loader factory
    # ========================================================

    def make_loader(
        indices,
        mode,
        shuffle=False
    ):

        indices = torch.tensor(
            indices,
            dtype=torch.long
        )

        if mode == "bert":

            dataset = TensorDataset(
                bert_tensor[indices],
                y_tensor[indices]
            )

        elif mode == "gnn":

            dataset = TensorDataset(
                gnn_tensor[indices],
                y_tensor[indices]
            )

        elif mode == "early_concat":

            dataset = TensorDataset(
                bert_tensor[indices],
                gnn_tensor[indices],
                y_tensor[indices]
            )

        else:

            raise ValueError(
                mode
            )

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=(
                device.type == "cuda"
            )
        )

    # ========================================================
    # Three ablations
    # ========================================================

    experiments = [
        (
            "bert_only",
            "bert",
            BERTOnlyClassifier(
                num_labels=len(
                    target_tags
                ),
                dropout=DROPOUT
            )
        ),
        (
            "gnn_only",
            "gnn",
            GNNOnlyClassifier(
                num_labels=len(
                    target_tags
                ),
                dropout=DROPOUT
            )
        ),
        (
            "early_concat",
            "early_concat",
            EarlyConcatClassifier(
                num_labels=len(
                    target_tags
                ),
                dropout=DROPOUT
            )
        ),
    ]

    summaries = []

    for (
        model_name,
        mode,
        model
    ) in experiments:

        train_loader = make_loader(
            train_idx,
            mode,
            shuffle=True
        )

        val_loader = make_loader(
            val_idx,
            mode
        )

        test_loader = make_loader(
            test_idx,
            mode
        )

        summary = train_one_model(
            model_name=model_name,
            mode=mode,
            model=model,
            train_loader=
                train_loader,
            val_loader=
                val_loader,
            test_loader=
                test_loader,
            pos_weight=
                pos_weight,
            target_tags=
                target_tags,
            device=device,
        )

        summaries.append(
            summary
        )

    # ========================================================
    # Comparison table
    # ========================================================

    comparison_rows = []

    for summary in summaries:

        comparison_rows.append(
            {
                "model":
                    summary["model"],
                "best_epoch":
                    summary[
                        "best_epoch"
                    ],
                "threshold":
                    summary[
                        "validation_threshold"
                    ],
                "macro_f1":
                    summary[
                        "test"
                    ][
                        "macro_f1"
                    ],
                "micro_f1":
                    summary[
                        "test"
                    ][
                        "micro_f1"
                    ],
                "auc_pr":
                    summary[
                        "test"
                    ][
                        "mean_auc_pr"
                    ],
            }
        )

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        RESULTS_DIR
        / "cached_ablation_comparison.csv",
        index=False
    )

    print("\n")
    print("=" * 70)
    print("CACHED ABLATION COMPARISON")
    print("=" * 70)

    print(
        comparison.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
