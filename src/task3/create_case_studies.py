import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

import numpy as np
import pandas as pd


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
    load_task3_tokenizer,
)


DATASET_PATH = (
    REPO_DIR
    / "data/task3/task3_dataset.csv"
)

LABEL_CONFIG_PATH = (
    REPO_DIR
    / "data/task3/task3_label_config.json"
)

GRAPH_CACHE_PATH = (
    REPO_DIR
    / "data/task3/processed/task3_graph_cache.npz"
)

ENCODER_CACHE_PATH = (
    REPO_DIR
    / "data/task3/processed/task3_encoder_cache.npz"
)

TEST_OUTPUTS_PATH = (
    REPO_DIR
    / "results/task3/cross_attention/test_outputs.npz"
)

THRESHOLDS_PATH = (
    REPO_DIR
    / "results/task3/per_label_thresholds.csv"
)

OUTPUT_DIR = (
    REPO_DIR
    / "results/task3/cross_attention/case_studies"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Per-sample multilabel F1
# ============================================================

def sample_f1(
    true_labels,
    predicted_labels,
):

    tp = np.logical_and(
        true_labels == 1,
        predicted_labels == 1
    ).sum()

    fp = np.logical_and(
        true_labels == 0,
        predicted_labels == 1
    ).sum()

    fn = np.logical_and(
        true_labels == 1,
        predicted_labels == 0
    ).sum()

    denominator = (
        2 * tp
        + fp
        + fn
    )

    if denominator == 0:
        return np.nan

    return float(
        2 * tp
        / denominator
    )


# ============================================================
# Select three representative cases
# ============================================================

def select_cases(
    targets,
    predictions,
    probabilities,
):

    scores = np.asarray(
        [
            sample_f1(
                targets[i],
                predictions[i]
            )
            for i in range(
                len(targets)
            )
        ],
        dtype=np.float32
    )

    # Ignore clips with no positive target label
    valid = np.where(
        targets.sum(axis=1) > 0
    )[0]

    # --------------------------------------------------------
    # Case 1:
    # highest F1 among meaningful positive samples
    # --------------------------------------------------------

    strong_index = valid[
        np.nanargmax(
            scores[valid]
        )
    ]

    # --------------------------------------------------------
    # Case 2:
    # partially correct prediction, near F1 = 0.5
    # --------------------------------------------------------

    partial = valid[
        np.logical_and(
            scores[valid] > 0,
            scores[valid] < 1
        )
    ]

    if len(partial) > 0:

        partial_index = partial[
            np.argmin(
                np.abs(
                    scores[partial]
                    - 0.50
                )
            )
        ]

    else:

        partial_index = valid[
            np.argsort(
                scores[valid]
            )[
                len(valid) // 2
            ]
        ]

    # --------------------------------------------------------
    # Case 3:
    # F1 = 0 error case.
    #
    # Among complete failures, choose one where the model
    # made a relatively confident prediction.
    # --------------------------------------------------------

    error = valid[
        scores[valid] == 0
    ]

    if len(error) > 0:

        error_index = error[
            np.argmax(
                probabilities[
                    error
                ].max(axis=1)
            )
        ]

    else:

        error_index = valid[
            np.nanargmin(
                scores[valid]
            )
        ]

    return {
        "strong":
            (
                int(strong_index),
                float(
                    scores[
                        strong_index
                    ]
                )
            ),

        "partial":
            (
                int(partial_index),
                float(
                    scores[
                        partial_index
                    ]
                )
            ),

        "error":
            (
                int(error_index),
                float(
                    scores[
                        error_index
                    ]
                )
            ),
    }


# ============================================================
# Graph plotting
# ============================================================

def draw_audio_graph(
    ax,
    adjacency,
):

    num_nodes = (
        adjacency.shape[0]
    )

    x_positions = np.arange(
        num_nodes
    )

    y_positions = np.zeros(
        num_nodes
    )

    # --------------------------------------------------------
    # Draw unique undirected edges
    # --------------------------------------------------------

    for i in range(num_nodes):

        for j in range(
            i + 1,
            num_nodes
        ):

            if not (
                adjacency[i, j]
                or adjacency[j, i]
            ):
                continue

            # Temporal neighbour
            if abs(i - j) == 1:

                ax.plot(
                    [
                        x_positions[i],
                        x_positions[j]
                    ],
                    [
                        y_positions[i],
                        y_positions[j]
                    ],
                    linewidth=2
                )

            # Non-adjacent similarity edge
            else:

                patch = FancyArrowPatch(
                    (
                        x_positions[i],
                        y_positions[i]
                    ),
                    (
                        x_positions[j],
                        y_positions[j]
                    ),
                    arrowstyle="-",
                    connectionstyle="arc3,rad=0.25",
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.8
                )

                ax.add_patch(
                    patch
                )

    # --------------------------------------------------------
    # Nodes
    # --------------------------------------------------------

    ax.scatter(
        x_positions,
        y_positions,
        s=700,
        zorder=3
    )

    for node in range(
        num_nodes
    ):

        ax.text(
            x_positions[node],
            y_positions[node],
            str(node + 1),
            ha="center",
            va="center",
            fontsize=10,
            zorder=4
        )

    ax.set_xlim(
        -0.6,
        num_nodes - 0.4
    )

    ax.set_ylim(
        -0.7,
        1.2
    )

    ax.set_xticks(
        x_positions
    )

    ax.set_xticklabels(
        [
            f"{5*i}-{5*(i+1)}s"
            for i in range(
                num_nodes
            )
        ],
        fontsize=8
    )

    ax.set_yticks([])

    ax.set_title(
        "Audio segment graph"
    )

    # Temporal path explicitly required for interpretation
    ax.text(
        0.5,
        -0.30,
        "Temporal path: 1 → 2 → 3 → 4 → 5 → 6",
        transform=ax.transAxes,
        ha="center",
        fontsize=9
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            linewidth=2,
            label="Temporal edge"
        ),

        Line2D(
            [0],
            [0],
            linestyle="--",
            linewidth=1.5,
            label="Similarity edge"
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        fontsize=8
    )


# ============================================================
# Attention plotting
# ============================================================

def draw_attention(
    ax,
    tokens,
    weights,
):

    positions = np.arange(
        len(tokens)
    )

    ax.bar(
        positions,
        weights
    )

    ax.set_xticks(
        positions
    )

    ax.set_xticklabels(
        tokens,
        rotation=45,
        ha="right",
        fontsize=8
    )

    ax.set_ylabel(
        "Attention weight"
    )

    ax.set_title(
        "Graph-to-text cross-attention"
    )

    ax.grid(
        axis="y",
        alpha=0.20
    )


# ============================================================
# Prediction plotting
# ============================================================

def draw_predictions(
    ax,
    target_tags,
    true_labels,
    probabilities,
    thresholds,
):

    order = np.argsort(
        probabilities
    )

    probabilities = (
        probabilities[order]
    )

    true_labels = (
        true_labels[order]
    )

    thresholds = (
        thresholds[order]
    )

    ordered_tags = [
        target_tags[i]
        for i in order
    ]

    predicted = (
        probabilities
        >= thresholds
    )

    label_text = []

    for tag, truth, pred in zip(
        ordered_tags,
        true_labels,
        predicted
    ):

        if truth and pred:
            prefix = "[TP]"

        elif truth:
            prefix = "[T ]"

        elif pred:
            prefix = "[ P]"

        else:
            prefix = "[  ]"

        label_text.append(
            f"{prefix} {tag}"
        )

    y = np.arange(
        len(ordered_tags)
    )

    ax.barh(
        y,
        probabilities,
        alpha=0.75,
        label="Probability"
    )

    ax.scatter(
        thresholds,
        y,
        marker="x",
        s=35,
        label="Validation threshold"
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        label_text,
        fontsize=8
    )

    ax.set_xlim(
        0,
        1
    )

    ax.set_xlabel(
        "Probability"
    )

    ax.set_title(
        "True / predicted context labels"
    )

    ax.legend(
        fontsize=8,
        loc="lower right"
    )

    ax.grid(
        axis="x",
        alpha=0.20
    )


# ============================================================
# Edge summary
# ============================================================

def get_similarity_edges(
    adjacency
):

    edges = []

    num_nodes = (
        adjacency.shape[0]
    )

    for i in range(
        num_nodes
    ):

        for j in range(
            i + 1,
            num_nodes
        ):

            if (
                abs(i - j) > 1
                and (
                    adjacency[i, j]
                    or adjacency[j, i]
                )
            ):

                edges.append(
                    f"{i+1}-{j+1}"
                )

    if not edges:
        return "None"

    return "; ".join(
        edges
    )


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    dataset = pd.read_csv(
        DATASET_PATH,
        dtype={
            "clip_id": str
        }
    )

    graph_cache = np.load(
        GRAPH_CACHE_PATH
    )

    encoder_cache = np.load(
        ENCODER_CACHE_PATH
    )

    outputs = np.load(
        TEST_OUTPUTS_PATH
    )

    probabilities = (
        outputs[
            "probabilities"
        ]
        .astype(np.float32)
    )

    targets = (
        outputs[
            "targets"
        ]
        .astype(np.uint8)
    )

    attention_weights = (
        outputs[
            "attention_weights"
        ]
        .astype(np.float32)
    )

    test_indices = (
        outputs[
            "test_indices"
        ]
    )

    with open(
        LABEL_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(
            file
        )

    target_tags = (
        config[
            "target_tags"
        ]
    )

    # --------------------------------------------------------
    # Load cross-attention per-label thresholds
    # --------------------------------------------------------

    threshold_df = pd.read_csv(
        THRESHOLDS_PATH
    )

    threshold_df = threshold_df[
        threshold_df[
            "model"
        ]
        == "cross_attention"
    ].copy()

    threshold_lookup = (
        threshold_df
        .set_index(
            "tag"
        )[
            "threshold"
        ]
        .to_dict()
    )

    thresholds = np.asarray(
        [
            threshold_lookup[tag]
            for tag in target_tags
        ],
        dtype=np.float32
    )

    predictions = (
        probabilities
        >= thresholds[
            None,
            :
        ]
    ).astype(
        np.uint8
    )

    # --------------------------------------------------------
    # Select cases automatically
    # --------------------------------------------------------

    cases = select_cases(
        targets,
        predictions,
        probabilities
    )

    print(
        "Selected case positions:"
    )

    for name, (
        position,
        score
    ) in cases.items():

        print(
            f"{name:8s}: "
            f"test position {position}, "
            f"sample F1={score:.3f}"
        )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = (
        load_task3_tokenizer()
    )

    summary_rows = []

    case_names = [
        (
            "strong",
            "Case 1 — Strong / Correct"
        ),
        (
            "partial",
            "Case 2 — Partially Correct"
        ),
        (
            "error",
            "Case 3 — Difficult / Error"
        ),
    ]

    # --------------------------------------------------------
    # Create each case
    # --------------------------------------------------------

    for case_number, (
        case_key,
        case_title
    ) in enumerate(
        case_names,
        start=1
    ):

        (
            test_position,
            score
        ) = cases[
            case_key
        ]

        dataset_index = int(
            test_indices[
                test_position
            ]
        )

        row = dataset.iloc[
            dataset_index
        ]

        true_labels = (
            targets[
                test_position
            ]
        )

        predicted_labels = (
            predictions[
                test_position
            ]
        )

        probs = (
            probabilities[
                test_position
            ]
        )

        adjacency = (
            graph_cache[
                "adjacency"
            ][
                dataset_index
            ]
        )

        # ----------------------------------------------------
        # Real non-padding BERT tokens
        # ----------------------------------------------------

        ids = (
            encoder_cache[
                "input_ids"
            ][
                dataset_index
            ]
        )

        mask = (
            encoder_cache[
                "attention_mask"
            ][
                dataset_index
            ]
            .astype(bool)
        )

        token_ids = (
            ids[mask]
        )

        tokens = (
            tokenizer.convert_ids_to_tokens(
                token_ids.tolist()
            )
        )

        weights = (
            attention_weights[
                test_position
            ][
                :len(tokens)
            ]
        )

        # Normalize tiny float16 rounding differences
        weight_sum = weights.sum()

        if weight_sum > 0:
            weights = (
                weights
                / weight_sum
            )

        # ----------------------------------------------------
        # Human-readable labels
        # ----------------------------------------------------

        true_names = [
            target_tags[i]
            for i in range(
                len(target_tags)
            )
            if true_labels[i]
        ]

        predicted_names = [
            target_tags[i]
            for i in range(
                len(target_tags)
            )
            if predicted_labels[i]
        ]

        top_prediction_indices = (
            np.argsort(
                probs
            )[
                ::-1
            ][
                :5
            ]
        )

        top_predictions = [
            (
                target_tags[i],
                float(
                    probs[i]
                )
            )
            for i in (
                top_prediction_indices
            )
        ]

        top_attention_indices = (
            np.argsort(
                weights
            )[
                ::-1
            ][
                :min(
                    5,
                    len(weights)
                )
            ]
        )

        top_attention = [
            (
                tokens[i],
                float(
                    weights[i]
                )
            )
            for i in (
                top_attention_indices
            )
        ]

        similarity_edges = (
            get_similarity_edges(
                adjacency
            )
        )

        # ----------------------------------------------------
        # Figure
        # ----------------------------------------------------

        fig = plt.figure(
            figsize=(15, 11)
        )

        grid = (
            fig.add_gridspec(
                3,
                1,
                height_ratios=[
                    1.0,
                    1.1,
                    2.2
                ],
                hspace=0.50
            )
        )

        graph_ax = fig.add_subplot(
            grid[0]
        )

        attention_ax = fig.add_subplot(
            grid[1]
        )

        prediction_ax = fig.add_subplot(
            grid[2]
        )

        draw_audio_graph(
            graph_ax,
            adjacency
        )

        draw_attention(
            attention_ax,
            tokens,
            weights
        )

        draw_predictions(
            prediction_ax,
            target_tags,
            true_labels,
            probs,
            thresholds
        )

        text_preview = str(
            row["text"]
        )

        if len(
            text_preview
        ) > 100:

            text_preview = (
                text_preview[:97]
                + "..."
            )

        fig.suptitle(
            (
                f"{case_title}\n"
                f"Clip ID: {row['clip_id']} | "
                f"Sample F1: {score:.3f}\n"
                f"Semantic text: {text_preview}"
            ),
            fontsize=13
        )

        output_path = (
            OUTPUT_DIR
            / f"case_{case_number}_{case_key}.png"
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(
            fig
        )

        print(
            "\nSaved:",
            output_path
        )

        print(
            "  True:",
            true_names
        )

        print(
            "  Predicted:",
            predicted_names
        )

        print(
            "  Similarity edges:",
            similarity_edges
        )

        print(
            "  Top attention:",
            top_attention
        )

        # ----------------------------------------------------
        # Summary CSV
        # ----------------------------------------------------

        summary_rows.append(
            {
                "case":
                    case_number,

                "case_type":
                    case_key,

                "clip_id":
                    row["clip_id"],

                "dataset_index":
                    dataset_index,

                "mp3_path":
                    row["mp3_path"],

                "semantic_text":
                    row["text"],

                "sample_f1":
                    score,

                "true_labels":
                    "; ".join(
                        true_names
                    ),

                "predicted_labels":
                    "; ".join(
                        predicted_names
                    ),

                "top_predictions":
                    "; ".join(
                        [
                            f"{name}:{prob:.3f}"
                            for (
                                name,
                                prob
                            )
                            in top_predictions
                        ]
                    ),

                "top_attention_tokens":
                    "; ".join(
                        [
                            f"{token}:{weight:.3f}"
                            for (
                                token,
                                weight
                            )
                            in top_attention
                        ]
                    ),

                "temporal_path":
                    "1-2-3-4-5-6",

                "similarity_edges":
                    similarity_edges,
            }
        )

    # --------------------------------------------------------
    # Save summary table
    # --------------------------------------------------------

    summary = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        OUTPUT_DIR
        / "case_studies_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print(
        "\nSaved:",
        summary_path
    )

    print("\n")
    print("=" * 60)

    print(
        "TASK 3 CASE STUDIES COMPLETE"
    )

    print("=" * 60)

    print(
        summary[
            [
                "case",
                "case_type",
                "clip_id",
                "sample_f1",
                "true_labels",
                "predicted_labels",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
