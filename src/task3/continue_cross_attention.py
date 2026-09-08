import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path("/kaggle/working/CSE425_Project")

sys.path.insert(
    0,
    str(REPO_DIR / "src/task3")
)

from train_cross_attention import (
    Task3CrossAttentionModel,
    predict,
    tune_threshold,
    get_metrics,
)

GRAPH_CACHE_PATH = (
    REPO_DIR
    / "data/task3/processed/task3_graph_cache.npz"
)

ENCODER_CACHE_PATH = (
    REPO_DIR
    / "data/task3/processed/task3_encoder_cache.npz"
)

LABEL_CONFIG_PATH = (
    REPO_DIR
    / "data/task3/task3_label_config.json"
)

TASK1_CHECKPOINT = Path(
    "/kaggle/input/datasets/raiseenjahan/"
    "task1-distilbert-3-epoch-checkpoint/"
    "task1_finetuned_3ep_best_model.pt"
)

TASK2_CHECKPOINT = (
    REPO_DIR
    / "results/task2/graphsage/models/"
    "graphsage_best.pt"
)

RESULTS_DIR = (
    REPO_DIR
    / "results/task3/cross_attention"
)

OLD_CHECKPOINT_PATH = (
    RESULTS_DIR
    / "best_model_components.pt"
)

HISTORY_PATH = (
    RESULTS_DIR
    / "training_history.csv"
)


# ============================================================
# Continuation configuration
# ============================================================

BATCH_SIZE = 128

ADDITIONAL_EPOCHS = 7

PATIENCE = 3

GRAD_CLIP = 1.0

# Slightly lower learning rates for refinement
FUSION_LR = 1e-4
GNN_LR = 5e-5
BERT_LR = 1e-5

WEIGHT_DECAY = 1e-4


# ============================================================
# Helper: restore compact checkpoint
# ============================================================

def restore_checkpoint(
    model,
    checkpoint
):
    model.fusion.load_state_dict(
        checkpoint[
            "fusion_state_dict"
        ]
    )

    model.gnn.load_state_dict(
        checkpoint[
            "gnn_state_dict"
        ]
    )

    (
        model
        .bert
        .bert
        .transformer
        .layer[-1]
        .load_state_dict(
            checkpoint[
                "bert_last_layer_state_dict"
            ]
        )
    )


# ============================================================
# Main
# ============================================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("DEVICE:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # Load existing best result
    # --------------------------------------------------------

    old_checkpoint = torch.load(
        OLD_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    old_threshold = float(
        old_checkpoint[
            "validation_threshold"
        ]
    )

    history = pd.read_csv(
        HISTORY_PATH
    )

    stage2_history = history[
        history["stage"].str.contains(
            "Stage 2",
            regex=False
        )
    ]

    old_best_val_macro = float(
        stage2_history[
            "val_macro_f1"
        ].max()
    )

    print(
        "\nCurrent best validation Macro-F1:",
        round(old_best_val_macro, 6)
    )

    print(
        "Current validation threshold:",
        round(old_threshold, 2)
    )

    # --------------------------------------------------------
    # Load data caches
    # --------------------------------------------------------

    graph_cache = np.load(
        GRAPH_CACHE_PATH
    )

    encoder_cache = np.load(
        ENCODER_CACHE_PATH
    )

    x = torch.tensor(
        graph_cache["x"],
        dtype=torch.float32
    )

    adjacency = torch.tensor(
        graph_cache["adjacency"],
        dtype=torch.uint8
    )

    labels = torch.tensor(
        graph_cache["y"],
        dtype=torch.float32
    )

    input_ids = torch.tensor(
        encoder_cache["input_ids"],
        dtype=torch.long
    )

    attention_mask = torch.tensor(
        encoder_cache[
            "attention_mask"
        ],
        dtype=torch.long
    )

    train_idx = graph_cache[
        "train_idx"
    ]

    val_idx = graph_cache[
        "val_idx"
    ]

    test_idx = graph_cache[
        "test_idx"
    ]

    with open(
        LABEL_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        label_config = json.load(
            file
        )

    target_tags = (
        label_config["target_tags"]
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    def make_loader(
        indices,
        shuffle=False
    ):

        idx = torch.tensor(
            indices,
            dtype=torch.long
        )

        dataset = TensorDataset(
            input_ids[idx],
            attention_mask[idx],
            x[idx],
            adjacency[idx],
            labels[idx],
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

    train_loader = make_loader(
        train_idx,
        shuffle=True
    )

    val_loader = make_loader(
        val_idx
    )

    test_loader = make_loader(
        test_idx
    )

    # --------------------------------------------------------
    # Class weights from TRAIN only
    # --------------------------------------------------------

    train_labels = labels[
        torch.tensor(
            train_idx,
            dtype=torch.long
        )
    ].numpy()

    positives = train_labels.sum(
        axis=0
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

    pos_weight_np = np.clip(
        pos_weight_np,
        1.0,
        20.0
    )

    pos_weight = torch.tensor(
        pos_weight_np,
        dtype=torch.float32,
        device=device
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    # --------------------------------------------------------
    # Rebuild model and restore CURRENT best
    # --------------------------------------------------------

    print(
        "\nRestoring current best "
        "cross-attention model..."
    )

    model = Task3CrossAttentionModel(
        task1_checkpoint=
            TASK1_CHECKPOINT,
        task2_checkpoint=
            TASK2_CHECKPOINT,
        num_labels=
            len(target_tags),
    ).to(device)

    restore_checkpoint(
        model,
        old_checkpoint
    )

    model.enable_partial_finetuning()

    bert_trainable = [
        parameter
        for parameter
        in model.bert.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params":
                    model.fusion.parameters(),
                "lr":
                    FUSION_LR,
            },
            {
                "params":
                    model.gnn.parameters(),
                "lr":
                    GNN_LR,
            },
            {
                "params":
                    bert_trainable,
                "lr":
                    BERT_LR,
            },
        ],
        weight_decay=
            WEIGHT_DECAY
    )

    amp_enabled = (
        device.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled
    )

    # --------------------------------------------------------
    # Baseline fallback
    # --------------------------------------------------------

    best_val_macro = (
        old_best_val_macro
    )

    best_threshold = (
        old_threshold
    )

    best_components = None

    no_improvement = 0

    continuation_history = []

    # --------------------------------------------------------
    # Additional Stage-2 epochs
    # --------------------------------------------------------

    print("\n")
    print("=" * 72)
    print("CONTINUING STAGE 2")
    print("=" * 72)

    for epoch in range(
        1,
        ADDITIONAL_EPOCHS + 1
    ):

        model.train()

        running_loss = 0.0
        examples_seen = 0

        for batch in train_loader:

            (
                ids,
                mask,
                node_features,
                adj,
                targets,
            ) = batch

            ids = ids.to(
                device,
                non_blocking=True
            )

            mask = mask.to(
                device,
                non_blocking=True
            )

            node_features = (
                node_features.to(
                    device,
                    non_blocking=True
                )
            )

            adj = adj.to(
                device,
                non_blocking=True
            )

            targets = targets.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):

                logits = model(
                    ids,
                    mask,
                    node_features,
                    adj
                )

                loss = criterion(
                    logits,
                    targets
                )

            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for p
                    in model.parameters()
                    if p.requires_grad
                ],
                GRAD_CLIP
            )

            scaler.step(
                optimizer
            )

            scaler.update()

            batch_size = (
                targets.shape[0]
            )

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
        # Validation only for model selection
        # ----------------------------------------------------

        (
            val_probabilities,
            val_targets,
        ) = predict(
            model,
            val_loader,
            device
        )

        (
            threshold,
            val_macro
        ) = tune_threshold(
            val_targets,
            val_probabilities
        )

        val_metrics = get_metrics(
            val_targets,
            val_probabilities,
            threshold
        )

        continuation_history.append(
            {
                "continuation_epoch":
                    epoch,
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
            f"Epoch +{epoch:02d} | "
            f"Loss {train_loss:.4f} | "
            f"Val Macro-F1 "
            f"{val_metrics['macro_f1']:.4f} | "
            f"Val AUC-PR "
            f"{val_metrics['mean_auc_pr']:.4f} | "
            f"Threshold {threshold:.2f}"
        )

        # ----------------------------------------------------
        # Accept only genuine VALIDATION improvement
        # ----------------------------------------------------

        if (
            val_macro
            > best_val_macro
            + 1e-6
        ):

            best_val_macro = float(
                val_macro
            )

            best_threshold = float(
                threshold
            )

            best_components = {
                "fusion_state_dict":
                    deepcopy(
                        model
                        .fusion
                        .state_dict()
                    ),

                "gnn_state_dict":
                    deepcopy(
                        model
                        .gnn
                        .state_dict()
                    ),

                "bert_last_layer_state_dict":
                    deepcopy(
                        model
                        .bert
                        .bert
                        .transformer
                        .layer[-1]
                        .state_dict()
                    ),
            }

            no_improvement = 0

            print(
                "  -> New best validation model"
            )

        else:

            no_improvement += 1

        if (
            no_improvement
            >= PATIENCE
        ):

            print(
                "Early stopping continuation."
            )

            break

    # ========================================================
    # Choose model ONLY using validation performance
    # ========================================================

    if best_components is None:

        print(
            "\nNo validation improvement."
        )

        print(
            "Keeping original "
            "cross-attention model."
        )

        final_checkpoint = (
            old_checkpoint
        )

        restore_checkpoint(
            model,
            old_checkpoint
        )

    else:

        print(
            "\nValidation improved."
        )

        print(
            "Using continued "
            "cross-attention model."
        )

        final_checkpoint = {
            **best_components,

            "validation_threshold":
                best_threshold,

            "num_labels":
                len(target_tags),

            "target_tags":
                target_tags,
        }

        restore_checkpoint(
            model,
            final_checkpoint
        )

    # ========================================================
    # Test exactly the selected validation-best model
    # ========================================================

    (
        test_probabilities,
        test_targets,
    ) = predict(
        model,
        test_loader,
        device
    )

    test_metrics = get_metrics(
        test_targets,
        test_probabilities,
        float(
            final_checkpoint[
                "validation_threshold"
            ]
        )
    )

    print("\n")
    print("=" * 72)
    print("CONTINUED CROSS-ATTENTION RESULT")
    print("=" * 72)

    print(
        "Best validation Macro-F1:",
        round(
            best_val_macro,
            6
        )
    )

    print(
        "Threshold:",
        round(
            float(
                final_checkpoint[
                    "validation_threshold"
                ]
            ),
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

    # ========================================================
    # Save continuation history
    # ========================================================

    pd.DataFrame(
        continuation_history
    ).to_csv(
        RESULTS_DIR
        / "continuation_history.csv",
        index=False
    )

    # Only overwrite best checkpoint if validation improved.
    if best_components is not None:

        torch.save(
            final_checkpoint,
            OLD_CHECKPOINT_PATH
        )

        metrics_path = (
            RESULTS_DIR
            / "metrics.json"
        )

        with open(
            metrics_path,
            "r",
            encoding="utf-8"
        ) as file:

            metrics = json.load(
                file
            )

        metrics[
            "continued_training"
        ] = {
            "additional_epochs_requested":
                ADDITIONAL_EPOCHS,

            "best_validation_macro_f1":
                best_val_macro,

            "validation_threshold":
                best_threshold,

            "test":
                test_metrics,
        }

        with open(
            metrics_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metrics,
                file,
                indent=2
            )


if __name__ == "__main__":
    main()
