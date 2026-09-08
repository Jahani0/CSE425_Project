import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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

from fusion_model import (
    BERTOnlyClassifier,
    GNNOnlyClassifier,
    EarlyConcatClassifier,
)

from train_cached_ablations import (
    predict_probabilities,
)

from train_cross_attention import (
    Task3CrossAttentionModel,
    predict as predict_cross_attention,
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
    / "results/task3"
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "threshold_tuning"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 512

CROSS_BATCH_SIZE = 128

THRESHOLD_GRID = np.arange(
    0.05,
    0.951,
    0.05
)


# ============================================================
# Per-label threshold tuning
# ============================================================

def tune_per_label_thresholds(
    y_true,
    probabilities,
):

    num_labels = (
        y_true.shape[1]
    )

    thresholds = np.zeros(
        num_labels,
        dtype=np.float32
    )

    validation_f1 = np.zeros(
        num_labels,
        dtype=np.float32
    )

    for label_index in range(
        num_labels
    ):

        target = (
            y_true[:, label_index]
        )

        probs = (
            probabilities[
                :, label_index
            ]
        )

        best_threshold = 0.50
        best_f1 = -1.0

        for threshold in (
            THRESHOLD_GRID
        ):

            predictions = (
                probs >= threshold
            ).astype(np.int32)

            score = f1_score(
                target,
                predictions,
                zero_division=0
            )

            if score > best_f1:

                best_f1 = float(
                    score
                )

                best_threshold = float(
                    threshold
                )

        thresholds[
            label_index
        ] = best_threshold

        validation_f1[
            label_index
        ] = best_f1

    return (
        thresholds,
        validation_f1,
    )


# ============================================================
# Metrics
# ============================================================

def evaluate(
    y_true,
    probabilities,
    thresholds,
):

    predictions = (
        probabilities
        >= thresholds[None, :]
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

    ap_values = []

    for label_index in range(
        y_true.shape[1]
    ):

        target = (
            y_true[:, label_index]
        )

        if np.unique(target).size < 2:

            ap_values.append(
                np.nan
            )

        else:

            ap_values.append(
                average_precision_score(
                    target,
                    probabilities[
                        :, label_index
                    ]
                )
            )

    mean_auc_pr = float(
        np.nanmean(
            ap_values
        )
    )

    return {
        "macro_f1":
            float(macro_f1),

        "micro_f1":
            float(micro_f1),

        "mean_auc_pr":
            mean_auc_pr,
    }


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

    graph_cache = np.load(
        GRAPH_CACHE_PATH
    )

    encoder_cache = np.load(
        ENCODER_CACHE_PATH
    )

    bert_cls = (
        encoder_cache["bert_cls"]
        .astype(np.float32)
    )

    gnn_embeddings = (
        encoder_cache["gnn_embedding"]
        .astype(np.float32)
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

    x = torch.tensor(
        graph_cache["x"],
        dtype=torch.float32
    )

    adjacency = torch.tensor(
        graph_cache["adjacency"],
        dtype=torch.uint8
    )

    labels = (
        graph_cache["y"]
        .astype(np.float32)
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

    # ========================================================
    # Cached feature tensors
    # ========================================================

    bert_tensor = torch.tensor(
        bert_cls,
        dtype=torch.float32
    )

    gnn_tensor = torch.tensor(
        gnn_embeddings,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        labels,
        dtype=torch.float32
    )

    # ========================================================
    # Loader for cached ablations
    # ========================================================

    def make_cached_loader(
        indices,
        mode,
    ):

        idx = torch.tensor(
            indices,
            dtype=torch.long
        )

        if mode == "bert":

            dataset = TensorDataset(
                bert_tensor[idx],
                y_tensor[idx]
            )

        elif mode == "gnn":

            dataset = TensorDataset(
                gnn_tensor[idx],
                y_tensor[idx]
            )

        elif mode == "early_concat":

            dataset = TensorDataset(
                bert_tensor[idx],
                gnn_tensor[idx],
                y_tensor[idx]
            )

        else:

            raise ValueError(
                mode
            )

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

    # ========================================================
    # Three cached ablations
    # ========================================================

    experiments = [
        (
            "bert_only",
            "bert",
            BERTOnlyClassifier(
                num_labels=len(
                    target_tags
                )
            )
        ),

        (
            "gnn_only",
            "gnn",
            GNNOnlyClassifier(
                num_labels=len(
                    target_tags
                )
            )
        ),

        (
            "early_concat",
            "early_concat",
            EarlyConcatClassifier(
                num_labels=len(
                    target_tags
                )
            )
        ),
    ]

    comparison_rows = []

    threshold_rows = []

    for (
        model_name,
        mode,
        model
    ) in experiments:

        checkpoint_path = (
            RESULTS_DIR
            / "cached_ablations"
            / model_name
            / "best_model.pt"
        )

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            state_dict
        )

        model = model.to(
            device
        )

        val_loader = (
            make_cached_loader(
                val_idx,
                mode
            )
        )

        test_loader = (
            make_cached_loader(
                test_idx,
                mode
            )
        )

        (
            val_probabilities,
            val_targets
        ) = predict_probabilities(
            model,
            val_loader,
            device,
            mode
        )

        (
            test_probabilities,
            test_targets
        ) = predict_probabilities(
            model,
            test_loader,
            device,
            mode
        )

        (
            thresholds,
            validation_label_f1
        ) = tune_per_label_thresholds(
            val_targets,
            val_probabilities
        )

        metrics = evaluate(
            test_targets,
            test_probabilities,
            thresholds
        )

        comparison_rows.append(
            {
                "model":
                    model_name,

                "macro_f1":
                    metrics[
                        "macro_f1"
                    ],

                "micro_f1":
                    metrics[
                        "micro_f1"
                    ],

                "auc_pr":
                    metrics[
                        "mean_auc_pr"
                    ],
            }
        )

        for i, tag in enumerate(
            target_tags
        ):

            threshold_rows.append(
                {
                    "model":
                        model_name,

                    "tag":
                        tag,

                    "threshold":
                        float(
                            thresholds[i]
                        ),

                    "validation_f1":
                        float(
                            validation_label_f1[i]
                        ),
                }
            )

    # ========================================================
    # Cross-attention
    # ========================================================

    print(
        "\nEvaluating final "
        "cross-attention model..."
    )

    cross_model = (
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

    checkpoint = torch.load(
        RESULTS_DIR
        / "cross_attention"
        / "best_model_components.pt",

        map_location="cpu",
        weights_only=False
    )

    cross_model.fusion.load_state_dict(
        checkpoint[
            "fusion_state_dict"
        ]
    )

    cross_model.gnn.load_state_dict(
        checkpoint[
            "gnn_state_dict"
        ]
    )

    (
        cross_model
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

    cross_model.eval()

    def make_cross_loader(
        indices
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
            y_tensor[idx],
        )

        return DataLoader(
            dataset,
            batch_size=
                CROSS_BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(
                device.type == "cuda"
            )
        )

    val_loader = make_cross_loader(
        val_idx
    )

    test_loader = make_cross_loader(
        test_idx
    )

    (
        val_probabilities,
        val_targets
    ) = predict_cross_attention(
        cross_model,
        val_loader,
        device
    )

    (
        test_probabilities,
        test_targets
    ) = predict_cross_attention(
        cross_model,
        test_loader,
        device
    )

    (
        thresholds,
        validation_label_f1
    ) = tune_per_label_thresholds(
        val_targets,
        val_probabilities
    )

    metrics = evaluate(
        test_targets,
        test_probabilities,
        thresholds
    )

    comparison_rows.append(
        {
            "model":
                "cross_attention",

            "macro_f1":
                metrics[
                    "macro_f1"
                ],

            "micro_f1":
                metrics[
                    "micro_f1"
                ],

            "auc_pr":
                metrics[
                    "mean_auc_pr"
                ],
        }
    )

    for i, tag in enumerate(
        target_tags
    ):

        threshold_rows.append(
            {
                "model":
                    "cross_attention",

                "tag":
                    tag,

                "threshold":
                    float(
                        thresholds[i]
                    ),

                "validation_f1":
                    float(
                        validation_label_f1[i]
                    ),
            }
        )

    # ========================================================
    # Save results
    # ========================================================

    comparison = pd.DataFrame(
        comparison_rows
    )

    thresholds_df = pd.DataFrame(
        threshold_rows
    )

    comparison.to_csv(
        OUTPUT_DIR
        / "per_label_threshold_comparison.csv",
        index=False
    )

    thresholds_df.to_csv(
        OUTPUT_DIR
        / "per_label_thresholds.csv",
        index=False
    )

    print("\n")
    print("=" * 72)

    print(
        "PER-LABEL THRESHOLD COMPARISON"
    )

    print("=" * 72)

    print(
        comparison.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
