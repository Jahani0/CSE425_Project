import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path(
    "/kaggle/working/CSE425_Project"
)

RESULTS_DIR = (
    REPO_DIR
    / "results/task3"
)

CROSS_DIR = (
    RESULTS_DIR
    / "cross_attention"
)

COMPARISON_PATH = (
    RESULTS_DIR
    / "final_model_comparison.csv"
)

TEST_OUTPUTS_PATH = (
    CROSS_DIR
    / "test_outputs.npz"
)

LABEL_CONFIG_PATH = (
    REPO_DIR
    / "data/task3/task3_label_config.json"
)

DATASET_PATH = (
    REPO_DIR
    / "data/task3/task3_dataset.csv"
)


# ============================================================
# Reproducibility
# ============================================================

RANDOM_STATE = 42

MAX_PER_CLASS = 250


# ============================================================
# Model comparison figure
# ============================================================

def create_model_comparison():

    comparison = pd.read_csv(
        COMPARISON_PATH
    )

    x = np.arange(
        len(comparison)
    )

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bars1 = ax.bar(
        x - width / 2,
        comparison["macro_f1"],
        width,
        label="Macro-F1"
    )

    bars2 = ax.bar(
        x + width / 2,
        comparison["auc_pr"],
        width,
        label="AUC-PR"
    )

    ax.set_ylabel(
        "Score"
    )

    ax.set_title(
        "Task 3 Model Comparison"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        comparison["model"],
        rotation=15,
        ha="right"
    )

    ax.set_ylim(
        0,
        max(
            comparison[
                ["macro_f1", "auc_pr"]
            ]
            .max()
            .max()
            + 0.10,
            0.60
        )
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    # Add values above bars
    for bars in [bars1, bars2]:

        for bar in bars:

            height = (
                bar.get_height()
            )

            ax.text(
                bar.get_x()
                + bar.get_width() / 2,
                height + 0.008,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    fig.tight_layout()

    output_path = (
        RESULTS_DIR
        / "final_model_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        "Saved:",
        output_path
    )


# ============================================================
# Balanced exact-one-label sampling
# ============================================================

def select_single_label_samples(
    targets,
    label_indices,
    label_names,
):

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    selected_indices = []
    selected_labels = []

    subset = targets[
        :,
        label_indices
    ]

    # Keep only samples with exactly one
    # positive label in this category.
    positive_count = (
        subset.sum(axis=1)
    )

    single_mask = (
        positive_count == 1
    )

    candidate_indices = np.where(
        single_mask
    )[0]

    for local_label_index, label_name in enumerate(
        label_names
    ):

        candidates = (
            candidate_indices[
                subset[
                    candidate_indices,
                    local_label_index
                ] == 1
            ]
        )

        if len(candidates) == 0:
            continue

        if len(candidates) > MAX_PER_CLASS:

            candidates = rng.choice(
                candidates,
                size=MAX_PER_CLASS,
                replace=False
            )

        selected_indices.extend(
            candidates.tolist()
        )

        selected_labels.extend(
            [label_name]
            * len(candidates)
        )

    selected_indices = np.asarray(
        selected_indices,
        dtype=np.int64
    )

    selected_labels = np.asarray(
        selected_labels,
        dtype=object
    )

    return (
        selected_indices,
        selected_labels
    )


# ============================================================
# t-SNE helper
# ============================================================

def run_tsne(
    embeddings,
    selected_indices,
):

    selected_embeddings = (
        embeddings[
            selected_indices
        ]
        .astype(np.float32)
    )

    # Standardize before dimensionality reduction.
    standardized = (
        StandardScaler()
        .fit_transform(
            selected_embeddings
        )
    )

    # PCA before t-SNE improves speed and removes
    # redundant high-dimensional variation.
    pca_dim = min(
        50,
        standardized.shape[1],
        standardized.shape[0] - 1
    )

    pca = PCA(
        n_components=pca_dim,
        random_state=RANDOM_STATE
    )

    reduced = pca.fit_transform(
        standardized
    )

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    coordinates = (
        tsne.fit_transform(
            reduced
        )
    )

    return coordinates


# ============================================================
# t-SNE plotting
# ============================================================

def create_tsne_plot(
    embeddings,
    targets,
    test_indices,
    label_indices,
    label_names,
    category_name,
):

    (
        selected_indices,
        selected_labels,
    ) = select_single_label_samples(
        targets,
        label_indices,
        label_names
    )

    print(
        f"\n{category_name} t-SNE samples:",
        len(selected_indices)
    )

    if len(selected_indices) < 50:

        raise RuntimeError(
            f"Too few {category_name} "
            "samples for t-SNE."
        )

    coordinates = run_tsne(
        embeddings,
        selected_indices
    )

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    unique_labels = list(
        dict.fromkeys(
            selected_labels.tolist()
        )
    )

    for label in unique_labels:

        mask = (
            selected_labels
            == label
        )

        ax.scatter(
            coordinates[
                mask,
                0
            ],
            coordinates[
                mask,
                1
            ],
            s=18,
            alpha=0.70,
            label=label
        )

    ax.set_title(
        f"t-SNE of Cross-Attention Fusion Embeddings — "
        f"{category_name}"
    )

    ax.set_xlabel(
        "t-SNE dimension 1"
    )

    ax.set_ylabel(
        "t-SNE dimension 2"
    )

    ax.legend(
        bbox_to_anchor=(
            1.02,
            1
        ),
        loc="upper left",
        fontsize=8
    )

    ax.grid(
        alpha=0.15
    )

    fig.tight_layout()

    output_path = (
        CROSS_DIR
        / f"tsne_{category_name.lower()}.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Save coordinates for reproducibility
    coordinate_df = pd.DataFrame(
        {
            "category":
                category_name,

            "test_position":
                selected_indices,

            "dataset_index":
                test_indices[
                    selected_indices
                ],

            "label":
                selected_labels,

            "tsne_x":
                coordinates[:, 0],

            "tsne_y":
                coordinates[:, 1],
        }
    )

    print(
        "Saved:",
        output_path
    )

    return coordinate_df


# ============================================================
# Main
# ============================================================

def main():

    print(
        "Creating final Task 3 visualizations..."
    )

    # --------------------------------------------------------
    # Final comparison figure
    # --------------------------------------------------------

    create_model_comparison()

    # --------------------------------------------------------
    # Load final fusion outputs
    # --------------------------------------------------------

    outputs = np.load(
        TEST_OUTPUTS_PATH
    )

    embeddings = (
        outputs[
            "fusion_embeddings"
        ]
        .astype(np.float32)
    )

    targets = (
        outputs[
            "targets"
        ]
        .astype(np.uint8)
    )

    test_indices = (
        outputs[
            "test_indices"
        ]
    )

    print(
        "\nFusion embeddings:",
        embeddings.shape
    )

    print(
        "Targets:",
        targets.shape
    )

    # --------------------------------------------------------
    # Load target categories
    # --------------------------------------------------------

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

    genre_targets = (
        config[
            "genre_targets"
        ]
    )

    mood_targets = (
        config[
            "mood_targets"
        ]
    )

    genre_indices = [
        target_tags.index(
            label
        )
        for label in genre_targets
    ]

    mood_indices = [
        target_tags.index(
            label
        )
        for label in mood_targets
    ]

    # --------------------------------------------------------
    # Genre t-SNE
    # --------------------------------------------------------

    genre_df = create_tsne_plot(
        embeddings=
            embeddings,

        targets=
            targets,

        test_indices=
            test_indices,

        label_indices=
            genre_indices,

        label_names=
            genre_targets,

        category_name=
            "Genre",
    )

    # --------------------------------------------------------
    # Mood t-SNE
    # --------------------------------------------------------

    mood_df = create_tsne_plot(
        embeddings=
            embeddings,

        targets=
            targets,

        test_indices=
            test_indices,

        label_indices=
            mood_indices,

        label_names=
            mood_targets,

        category_name=
            "Mood",
    )

    # --------------------------------------------------------
    # Save combined coordinates
    # --------------------------------------------------------

    coordinates = pd.concat(
        [
            genre_df,
            mood_df
        ],
        ignore_index=True
    )

    coordinate_path = (
        CROSS_DIR
        / "tsne_coordinates.csv"
    )

    coordinates.to_csv(
        coordinate_path,
        index=False
    )

    print(
        "\nSaved:",
        coordinate_path
    )

    print("\n")
    print("=" * 60)

    print(
        "TASK 3 VISUALIZATION COMPLETE"
    )

    print("=" * 60)

    print(
        "Model comparison figure: "
        "final_model_comparison.png"
    )

    print(
        "Genre t-SNE: "
        "cross_attention/tsne_genre.png"
    )

    print(
        "Mood t-SNE: "
        "cross_attention/tsne_mood.png"
    )


if __name__ == "__main__":
    main()
