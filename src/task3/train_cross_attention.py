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

REPO_DIR = Path(
    "/kaggle/working/CSE425_Project"
)

sys.path.insert(
    0,
    str(REPO_DIR / "src/task3")
)

from bert_encoder import (
    Task3BERTEncoder,
)

from gnn_encoder import (
    Task3GraphSAGEEncoder,
)

from fusion_model import (
    CrossAttentionFusion,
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

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Configuration
# ============================================================

SEED = 42

BATCH_SIZE = 128

NUM_NODES = 6

NUM_LABELS = 17

DROPOUT = 0.30

# ---------------- Stage 1 ----------------
# Frozen encoders; train fusion only

STAGE1_MAX_EPOCHS = 12
STAGE1_PATIENCE = 4
STAGE1_LR = 1e-3


# ---------------- Stage 2 ----------------
# Partial end-to-end fine-tuning

STAGE2_MAX_EPOCHS = 5
STAGE2_PATIENCE = 2

FUSION_LR = 3e-4
GNN_LR = 1e-4
BERT_LR = 2e-5

WEIGHT_DECAY = 1e-4

GRAD_CLIP = 1.0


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
# Dense cached graph -> PyG mini-batch
# ============================================================

def dense_graph_batch_to_pyg(
    x_batch,
    adjacency_batch,
    device,
):

    batch_size = (
        x_batch.shape[0]
    )

    feature_dim = (
        x_batch.shape[-1]
    )

    # [B, 6, 32]
    # ->
    # [B*6, 32]

    x = (
        x_batch
        .reshape(
            batch_size * NUM_NODES,
            feature_dim
        )
        .to(
            device,
            non_blocking=True
        )
    )

    # Find all directed edges
    graph_id, source, target = (
        torch.nonzero(
            adjacency_batch,
            as_tuple=True
        )
    )

    global_source = (
        graph_id * NUM_NODES
        + source
    )

    global_target = (
        graph_id * NUM_NODES
        + target
    )

    edge_index = torch.stack(
        [
            global_source,
            global_target,
        ],
        dim=0
    ).long().to(
        device,
        non_blocking=True
    )

    batch_vector = (
        torch.arange(
            batch_size,
            device=device
        )
        .repeat_interleave(
            NUM_NODES
        )
    )

    return (
        x,
        edge_index,
        batch_vector,
    )


# ============================================================
# Complete Task 3 cross-attention model
# ============================================================

class Task3CrossAttentionModel(nn.Module):

    def __init__(
        self,
        task1_checkpoint,
        task2_checkpoint,
        num_labels=NUM_LABELS,
    ):
        super().__init__()

        self.bert = Task3BERTEncoder(
            checkpoint_path=
                task1_checkpoint,
            freeze=True
        )

        self.gnn = Task3GraphSAGEEncoder(
            checkpoint_path=
                task2_checkpoint,
            dropout=DROPOUT,
            freeze=True
        )

        self.fusion = (
            CrossAttentionFusion(
                num_labels=num_labels,
                attention_dim=256,
                hidden_dim=256,
                dropout=0.20,
            )
        )

    def freeze_encoders(self):

        self.bert.freeze_all()
        self.gnn.freeze_all()

        for parameter in (
            self.fusion.parameters()
        ):
            parameter.requires_grad = True

    def enable_partial_finetuning(self):

        # Required Task 3 final stage:
        # backprop through fusion,
        # GNN and PARTIAL BERT.

        self.bert.unfreeze_last_n_layers(
            n_layers=1
        )

        self.gnn.unfreeze_all()

        for parameter in (
            self.fusion.parameters()
        ):
            parameter.requires_grad = True

    def forward(
        self,
        input_ids,
        attention_mask,
        node_features,
        adjacency,
        return_details=False,
    ):

        (
            x,
            edge_index,
            batch_vector,
        ) = dense_graph_batch_to_pyg(
            node_features,
            adjacency,
            input_ids.device
        )

        H_text, _ = self.bert(
            input_ids,
            attention_mask
        )

        g = self.gnn(
            x,
            edge_index,
            batch_vector
        )

        return self.fusion(
            graph_embedding=g,
            token_hidden=H_text,
            attention_mask=attention_mask,
            return_details=return_details,
        )


# ============================================================
# Metrics
# ============================================================

def mean_auc_pr(
    y_true,
    probabilities,
):

    scores = []

    for index in range(
        y_true.shape[1]
    ):

        target = y_true[:, index]

        if np.unique(
            target
        ).size < 2:

            scores.append(
                np.nan
            )

            continue

        scores.append(
            average_precision_score(
                target,
                probabilities[:, index]
            )
        )

    return float(
        np.nanmean(scores)
    )


def tune_threshold(
    y_true,
    probabilities,
):

    best_threshold = 0.50
    best_macro_f1 = -1.0

    for threshold in (
        THRESHOLD_GRID
    ):

        predictions = (
            probabilities
            >= threshold
        ).astype(np.int32)

        macro_f1 = f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )

        if (
            macro_f1
            > best_macro_f1
        ):

            best_macro_f1 = float(
                macro_f1
            )

            best_threshold = float(
                threshold
            )

    return (
        best_threshold,
        best_macro_f1,
    )


def get_metrics(
    y_true,
    probabilities,
    threshold,
):

    predictions = (
        probabilities
        >= threshold
    ).astype(np.int32)

    return {
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "micro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="micro",
                zero_division=0
            )
        ),
        "mean_auc_pr":
            mean_auc_pr(
                y_true,
                probabilities
            ),
    }


# ============================================================
# Prediction / evaluation
# ============================================================

def predict(
    model,
    loader,
    device,
    collect_details=False,
):

    model.eval()

    probabilities_all = []
    targets_all = []

    embeddings_all = []
    attention_all = []

    amp_enabled = (
        device.type == "cuda"
    )

    with torch.no_grad():

        for batch in loader:

            (
                input_ids,
                attention_mask,
                node_features,
                adjacency,
                targets,
            ) = batch

            input_ids = (
                input_ids
                .to(
                    device,
                    non_blocking=True
                )
            )

            attention_mask = (
                attention_mask
                .to(
                    device,
                    non_blocking=True
                )
            )

            node_features = (
                node_features
                .to(
                    device,
                    non_blocking=True
                )
            )

            adjacency = (
                adjacency
                .to(
                    device,
                    non_blocking=True
                )
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):

                output = model(
                    input_ids,
                    attention_mask,
                    node_features,
                    adjacency,
                    return_details=
                        collect_details,
                )

            if collect_details:

                logits = (
                    output["logits"]
                )

                embeddings_all.append(
                    output[
                        "fusion_embedding"
                    ]
                    .float()
                    .cpu()
                    .numpy()
                )

                attention_all.append(
                    output[
                        "attention_weights"
                    ]
                    .float()
                    .cpu()
                    .numpy()
                )

            else:

                logits = output

            probabilities_all.append(
                torch.sigmoid(
                    logits
                )
                .float()
                .cpu()
                .numpy()
            )

            targets_all.append(
                targets.numpy()
            )

    probabilities = np.concatenate(
        probabilities_all,
        axis=0
    )

    targets = np.concatenate(
        targets_all,
        axis=0
    )

    if collect_details:

        return (
            probabilities,
            targets,
            np.concatenate(
                embeddings_all,
                axis=0
            ),
            np.concatenate(
                attention_all,
                axis=0
            ),
        )

    return (
        probabilities,
        targets,
    )


# ============================================================
# One training stage
# ============================================================

def train_stage(
    stage_name,
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    max_epochs,
    patience,
):

    print("\n")
    print("=" * 72)
    print(stage_name)
    print("=" * 72)

    amp_enabled = (
        device.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled
    )

    best_macro_f1 = -1.0
    best_threshold = 0.50
    best_epoch = 0

    best_components = None

    no_improvement = 0

    history = []

    for epoch in range(
        1,
        max_epochs + 1
    ):

        model.train()

        running_loss = 0.0
        examples_seen = 0

        for batch in train_loader:

            (
                input_ids,
                attention_mask,
                node_features,
                adjacency,
                targets,
            ) = batch

            input_ids = (
                input_ids
                .to(
                    device,
                    non_blocking=True
                )
            )

            attention_mask = (
                attention_mask
                .to(
                    device,
                    non_blocking=True
                )
            )

            node_features = (
                node_features
                .to(
                    device,
                    non_blocking=True
                )
            )

            adjacency = (
                adjacency
                .to(
                    device,
                    non_blocking=True
                )
            )

            targets = (
                targets
                .to(
                    device,
                    non_blocking=True
                )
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
                    input_ids,
                    attention_mask,
                    node_features,
                    adjacency,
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
                    parameter
                    for parameter
                    in model.parameters()
                    if parameter.requires_grad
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
        # Validation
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
            macro_f1,
        ) = tune_threshold(
            val_targets,
            val_probabilities
        )

        metrics = get_metrics(
            val_targets,
            val_probabilities,
            threshold
        )

        history.append(
            {
                "stage":
                    stage_name,
                "epoch":
                    epoch,
                "train_loss":
                    train_loss,
                "val_macro_f1":
                    metrics[
                        "macro_f1"
                    ],
                "val_micro_f1":
                    metrics[
                        "micro_f1"
                    ],
                "val_auc_pr":
                    metrics[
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
            f"{metrics['macro_f1']:.4f} | "
            f"Val AUC-PR "
            f"{metrics['mean_auc_pr']:.4f} | "
            f"Threshold "
            f"{threshold:.2f}"
        )

        if (
            macro_f1
            > best_macro_f1
            + 1e-6
        ):

            best_macro_f1 = (
                macro_f1
            )

            best_threshold = (
                threshold
            )

            best_epoch = (
                epoch
            )

            # Store only components required
            # to reconstruct the Task 3 model.
            #
            # Do NOT duplicate the whole 250 MB
            # Task 1 DistilBERT checkpoint.

            best_components = {
                "fusion":
                    deepcopy(
                        model
                        .fusion
                        .state_dict()
                    ),

                "gnn":
                    deepcopy(
                        model
                        .gnn
                        .state_dict()
                    ),

                "bert_last_layer":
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

        else:

            no_improvement += 1

        if (
            no_improvement
            >= patience
        ):

            print(
                "Early stopping."
            )

            break

    print(
        "\nBest epoch:",
        best_epoch
    )

    print(
        "Best validation Macro-F1:",
        round(
            best_macro_f1,
            6
        )
    )

    print(
        "Best threshold:",
        round(
            best_threshold,
            2
        )
    )

    return (
        best_components,
        best_threshold,
        history,
    )


# ============================================================
# Load component checkpoint
# ============================================================

def restore_components(
    model,
    components,
):

    model.fusion.load_state_dict(
        components["fusion"]
    )

    model.gnn.load_state_dict(
        components["gnn"]
    )

    (
        model
        .bert
        .bert
        .transformer
        .layer[-1]
        .load_state_dict(
            components[
                "bert_last_layer"
            ]
        )
    )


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

    print("DEVICE:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # ========================================================
    # Load caches
    # ========================================================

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

    train_idx = (
        graph_cache["train_idx"]
    )

    val_idx = (
        graph_cache["val_idx"]
    )

    test_idx = (
        graph_cache["test_idx"]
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
        label_config["target_tags"]
    )

    print(
        "Samples:",
        len(labels)
    )

    print(
        "Targets:",
        len(target_tags)
    )

    print(
        "Splits:",
        len(train_idx),
        len(val_idx),
        len(test_idx)
    )

    # ========================================================
    # Training-only class weights
    # ========================================================

    train_labels = (
        labels[
            torch.tensor(
                train_idx,
                dtype=torch.long
            )
        ]
        .numpy()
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

    criterion = (
        nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )
    )

    # ========================================================
    # Data loaders
    # ========================================================

    def make_loader(
        indices,
        shuffle=False,
    ):

        indices = torch.tensor(
            indices,
            dtype=torch.long
        )

        dataset = TensorDataset(
            input_ids[indices],
            attention_mask[indices],
            x[indices],
            adjacency[indices],
            labels[indices],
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

    # ========================================================
    # Model
    # ========================================================

    print(
        "\nLoading pretrained "
        "Task 1 + Task 2 encoders..."
    )

    model = (
        Task3CrossAttentionModel(
            task1_checkpoint=
                TASK1_CHECKPOINT,
            task2_checkpoint=
                TASK2_CHECKPOINT,
            num_labels=
                len(target_tags),
        )
        .to(device)
    )

    # ========================================================
    # Stage 1: frozen encoders
    # ========================================================

    model.freeze_encoders()

    trainable_stage1 = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    print(
        "Stage 1 trainable parameters:",
        trainable_stage1
    )

    optimizer_stage1 = (
        torch.optim.AdamW(
            model.fusion.parameters(),
            lr=STAGE1_LR,
            weight_decay=WEIGHT_DECAY
        )
    )

    (
        stage1_components,
        stage1_threshold,
        stage1_history,
    ) = train_stage(
        stage_name=
            "Stage 1 - Frozen encoders",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=
            optimizer_stage1,
        criterion=criterion,
        device=device,
        max_epochs=
            STAGE1_MAX_EPOCHS,
        patience=
            STAGE1_PATIENCE,
    )

    restore_components(
        model,
        stage1_components
    )

    # ========================================================
    # Stage 2:
    # GraphSAGE + last DistilBERT layer
    # ========================================================

    print(
        "\nEnabling partial "
        "end-to-end fine-tuning..."
    )

    model.enable_partial_finetuning()

    trainable_stage2 = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    print(
        "Stage 2 trainable parameters:",
        trainable_stage2
    )

    bert_trainable = [
        parameter
        for parameter
        in model.bert.parameters()
        if parameter.requires_grad
    ]

    optimizer_stage2 = (
        torch.optim.AdamW(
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
    )

    (
        stage2_components,
        final_threshold,
        stage2_history,
    ) = train_stage(
        stage_name=
            "Stage 2 - Partial end-to-end fine-tuning",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=
            optimizer_stage2,
        criterion=criterion,
        device=device,
        max_epochs=
            STAGE2_MAX_EPOCHS,
        patience=
            STAGE2_PATIENCE,
    )

    # ========================================================
    # Final model = best Stage 2
    # ========================================================

    restore_components(
        model,
        stage2_components
    )

    # ========================================================
    # FINAL TEST
    #
    # Threshold remains validation-selected.
    # ========================================================

    (
        test_probabilities,
        test_targets,
        fusion_embeddings,
        attention_weights,
    ) = predict(
        model,
        test_loader,
        device,
        collect_details=True
    )

    test_metrics = get_metrics(
        test_targets,
        test_probabilities,
        final_threshold
    )

    print("\n")
    print("=" * 72)
    print("FINAL CROSS-ATTENTION TEST RESULT")
    print("=" * 72)

    print(
        "Threshold:",
        round(
            final_threshold,
            2
        )
    )

    print(
        "Macro-F1:",
        round(
            test_metrics[
                "macro_f1"
            ],
            6
        )
    )

    print(
        "Micro-F1:",
        round(
            test_metrics[
                "micro_f1"
            ],
            6
        )
    )

    print(
        "Mean AUC-PR:",
        round(
            test_metrics[
                "mean_auc_pr"
            ],
            6
        )
    )

    # ========================================================
    # Save compact model components
    # ========================================================

    checkpoint = {
        "fusion_state_dict":
            stage2_components[
                "fusion"
            ],

        "gnn_state_dict":
            stage2_components[
                "gnn"
            ],

        "bert_last_layer_state_dict":
            stage2_components[
                "bert_last_layer"
            ],

        "validation_threshold":
            final_threshold,

        "num_labels":
            len(target_tags),

        "target_tags":
            target_tags,
    }

    checkpoint_path = (
        RESULTS_DIR
        / "best_model_components.pt"
    )

    torch.save(
        checkpoint,
        checkpoint_path
    )

    # ========================================================
    # Save final outputs for:
    # t-SNE + case studies later
    # ========================================================

    np.savez_compressed(
        RESULTS_DIR
        / "test_outputs.npz",

        probabilities=
            test_probabilities
            .astype(np.float16),

        targets=
            test_targets
            .astype(np.uint8),

        fusion_embeddings=
            fusion_embeddings
            .astype(np.float16),

        attention_weights=
            attention_weights
            .astype(np.float16),

        test_indices=
            test_idx,
    )

    # ========================================================
    # Save histories
    # ========================================================

    history = pd.DataFrame(
        stage1_history
        + stage2_history
    )

    history.to_csv(
        RESULTS_DIR
        / "training_history.csv",
        index=False
    )

    metrics = {
        "model":
            "cross_attention",

        "training":
            {
                "stage1":
                    "frozen BERT + frozen GNN",

                "stage2":
                    "full GNN + last DistilBERT layer + fusion",
            },

        "validation_threshold":
            float(
                final_threshold
            ),

        "test":
            test_metrics,
    }

    with open(
        RESULTS_DIR
        / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2
        )

    # ========================================================
    # Training plot
    # ========================================================

    plt.figure(
        figsize=(8, 4)
    )

    for stage in (
        history["stage"]
        .unique()
    ):

        subset = history[
            history["stage"]
            == stage
        ]

        plt.plot(
            range(
                1,
                len(subset) + 1
            ),
            subset[
                "val_macro_f1"
            ],
            marker="o",
            label=stage
        )

    plt.xlabel(
        "Epoch within stage"
    )

    plt.ylabel(
        "Validation Macro-F1"
    )

    plt.title(
        "Cross-Attention Training"
    )

    plt.legend()

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "val_macro_f1_curve.png",
        dpi=160
    )

    plt.close()

    # ========================================================
    # Checkpoint size
    # ========================================================

    checkpoint_mb = (
        checkpoint_path
        .stat()
        .st_size
        / (1024 ** 2)
    )

    print(
        "\nCompact checkpoint size:",
        round(
            checkpoint_mb,
            2
        ),
        "MB"
    )

    print(
        "Saved results:",
        RESULTS_DIR
    )


if __name__ == "__main__":
    main()
