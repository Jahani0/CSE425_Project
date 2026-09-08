import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

REPO_DIR = "/kaggle/working/CSE425_Project"

sys.path.insert(
    0,
    os.path.join(REPO_DIR, "src/task3")
)

from audio_features import (
    extract_track_node_features,
    SAMPLE_RATE,
    TARGET_DURATION,
    SEGMENT_DURATION,
    NODE_FEATURE_DIM,
)

from graph_builder import (
    get_nonadjacent_chroma_similarities,
)


DATASET_PATH = os.path.join(
    REPO_DIR,
    "data/task3/task3_dataset.csv"
)

LABEL_CONFIG_PATH = os.path.join(
    REPO_DIR,
    "data/task3/task3_label_config.json"
)

AUDIO_DIR = os.path.join(
    REPO_DIR,
    "data/task3/audio"
)

PROCESSED_DIR = os.path.join(
    REPO_DIR,
    "data/task3/processed"
)

STATS_PATH = os.path.join(
    REPO_DIR,
    "data/task3/task3_preprocessing_stats.json"
)


# ============================================================
# Graph configuration
# ============================================================

# 90th percentile keeps similarity edges sparse.
# With 10 non-adjacent pairs per six-node graph,
# this adds roughly one undirected similarity pair
# per graph on average.

SIMILARITY_QUANTILE = 0.90

MAX_WORKERS = min(
    4,
    os.cpu_count() or 1
)


# ============================================================
# Worker
# ============================================================

def extract_one(task):

    index, relative_path = task

    audio_path = os.path.join(
        AUDIO_DIR,
        relative_path
    )

    try:

        features = (
            extract_track_node_features(
                audio_path
            )
        )

        return (
            index,
            features,
            None
        )

    except Exception as error:

        return (
            index,
            None,
            repr(error)
        )


# ============================================================
# Main
# ============================================================

def main():

    warnings.filterwarnings("ignore")

    os.makedirs(
        PROCESSED_DIR,
        exist_ok=True
    )

    print("Loading Task 3 dataset...")

    dataset = pd.read_csv(
        DATASET_PATH,
        dtype={"clip_id": str}
    )

    with open(
        LABEL_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        label_config = json.load(file)

    target_tags = (
        label_config["target_tags"]
    )

    total = len(dataset)

    print("Clips:", total)
    print("Targets:", len(target_tags))
    print("CPU workers:", MAX_WORKERS)

    # ========================================================
    # Extract raw node features
    # ========================================================

    raw_features = np.zeros(
        (
            total,
            6,
            NODE_FEATURE_DIM
        ),
        dtype=np.float32
    )

    tasks = [
        (
            index,
            relative_path
        )
        for index, relative_path
        in enumerate(
            dataset["mp3_path"].tolist()
        )
    ]

    errors = []

    print(
        "\nExtracting MFCC + chroma "
        "node features..."
    )

    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        results = executor.map(
            extract_one,
            tasks,
            chunksize=8
        )

        for completed, result in enumerate(
            results,
            start=1
        ):

            index, features, error = result

            if error is not None:

                errors.append(
                    (
                        index,
                        dataset.iloc[index][
                            "clip_id"
                        ],
                        error
                    )
                )

            else:

                raw_features[index] = (
                    features
                )

            if (
                completed % 500 == 0
                or completed == total
            ):

                print(
                    f"Features: "
                    f"{completed}/{total}"
                )

    if errors:

        print(
            "\nFeature extraction errors:",
            len(errors)
        )

        for error in errors[:20]:
            print(error)

        raise RuntimeError(
            "Feature extraction failed "
            "for one or more clips."
        )

    if not np.isfinite(
        raw_features
    ).all():

        raise RuntimeError(
            "Non-finite feature values found."
        )

    raw_path = os.path.join(
        PROCESSED_DIR,
        "raw_node_features.npy"
    )

    np.save(
        raw_path,
        raw_features
    )

    print(
        "\nSaved raw node features:",
        raw_path
    )

    print(
        "Raw feature shape:",
        raw_features.shape
    )

    # ========================================================
    # Labels
    # ========================================================

    labels = dataset[
        target_tags
    ].to_numpy(
        dtype=np.float32
    )

    labels_path = os.path.join(
        PROCESSED_DIR,
        "labels.npy"
    )

    np.save(
        labels_path,
        labels
    )

    # ========================================================
    # Split indices
    # ========================================================

    train_indices = np.where(
        dataset["split"].to_numpy()
        == "train"
    )[0]

    val_indices = np.where(
        dataset["split"].to_numpy()
        == "val"
    )[0]

    test_indices = np.where(
        dataset["split"].to_numpy()
        == "test"
    )[0]

    split_path = os.path.join(
        PROCESSED_DIR,
        "split_indices.npz"
    )

    np.savez(
        split_path,
        train=train_indices,
        val=val_indices,
        test=test_indices
    )

    # ========================================================
    # TRAINING-ONLY normalization statistics
    # ========================================================

    print(
        "\nComputing training-only "
        "normalization statistics..."
    )

    train_nodes = (
        raw_features[
            train_indices
        ]
        .reshape(
            -1,
            NODE_FEATURE_DIM
        )
    )

    feature_mean = (
        train_nodes.mean(
            axis=0
        )
        .astype(np.float32)
    )

    feature_std = (
        train_nodes.std(
            axis=0
        )
        .astype(np.float32)
    )

    feature_std[
        feature_std < 1e-8
    ] = 1.0

    normalized_features = (
        (
            raw_features
            - feature_mean[None, None, :]
        )
        / feature_std[None, None, :]
    ).astype(np.float32)

    if not np.isfinite(
        normalized_features
    ).all():

        raise RuntimeError(
            "Non-finite normalized "
            "features found."
        )

    normalized_path = os.path.join(
        PROCESSED_DIR,
        "node_features_normalized.npy"
    )

    np.save(
        normalized_path,
        normalized_features
    )

    np.save(
        os.path.join(
            PROCESSED_DIR,
            "feature_mean.npy"
        ),
        feature_mean
    )

    np.save(
        os.path.join(
            PROCESSED_DIR,
            "feature_std.npy"
        ),
        feature_std
    )

    # ========================================================
    # TRAINING-ONLY similarity threshold
    # ========================================================

    print(
        "Computing training-only "
        "chroma similarity threshold..."
    )

    similarity_values = []

    # IMPORTANT:
    # Calculate similarity from RAW chroma features,
    # before feature standardization.

    for count, index in enumerate(
        train_indices,
        start=1
    ):

        similarities = (
            get_nonadjacent_chroma_similarities(
                raw_features[index]
            )
        )

        similarity_values.append(
            similarities
        )

        if count % 3000 == 0:
            print(
                "Similarity graphs:",
                f"{count}/{len(train_indices)}"
            )

    similarity_values = np.concatenate(
        similarity_values
    )

    tau = float(
        np.quantile(
            similarity_values,
            SIMILARITY_QUANTILE
        )
    )

    print(
        "\nSimilarity values:",
        len(similarity_values)
    )

    print(
        "Similarity quantile:",
        SIMILARITY_QUANTILE
    )

    print(
        "Final training-only tau:",
        round(tau, 6)
    )

    # ========================================================
    # Save lightweight preprocessing metadata
    # ========================================================

    stats = {
        "num_clips": int(total),
        "num_train": int(
            len(train_indices)
        ),
        "num_val": int(
            len(val_indices)
        ),
        "num_test": int(
            len(test_indices)
        ),
        "sample_rate": SAMPLE_RATE,
        "target_duration_seconds":
            TARGET_DURATION,
        "segment_duration_seconds":
            SEGMENT_DURATION,
        "num_nodes_per_graph": 6,
        "node_feature_dim":
            NODE_FEATURE_DIM,
        "mfcc_dim": 20,
        "chroma_dim": 12,
        "similarity_quantile":
            SIMILARITY_QUANTILE,
        "similarity_threshold_tau":
            tau,
        "training_similarity_count":
            int(len(similarity_values)),
        "feature_mean":
            feature_mean.tolist(),
        "feature_std":
            feature_std.tolist(),
    }

    with open(
        STATS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            stats,
            file,
            indent=2
        )

    print(
        "\nSaved preprocessing stats:",
        STATS_PATH
    )

    print(
        "\nPREPROCESSING COMPLETE"
    )

    print(
        "Normalized feature shape:",
        normalized_features.shape
    )

    print(
        "Train / Val / Test:",
        len(train_indices),
        len(val_indices),
        len(test_indices)
    )

    print(
        "Tau:",
        round(tau, 6)
    )


if __name__ == "__main__":
    main()
