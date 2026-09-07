import os
import json
import numpy as np
import pandas as pd
import librosa
import torch

from tqdm.auto import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from torch_geometric.data import Data


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 22050
TRACK_SECONDS = 30
SEGMENT_SECONDS = 5
N_MFCC = 20

# Estimated previously from TRAINING DATA ONLY
TAU = 0.9942

segment_length = SAMPLE_RATE * SEGMENT_SECONDS
num_segments = TRACK_SECONDS // SEGMENT_SECONDS


# ============================================================
# LOCAL PROJECT PATHS
# ============================================================

TASK2_DIR = "data/task2"

PROCESSED_DIR = os.path.join(
    TASK2_DIR,
    "processed"
)

SPLIT_DIR = os.path.join(
    TASK2_DIR,
    "splits"
)

GRAPH_ROOT = os.path.join(
    PROCESSED_DIR,
    "graphs"
)

TRAIN_GRAPH_DIR = os.path.join(
    GRAPH_ROOT,
    "train"
)

VAL_GRAPH_DIR = os.path.join(
    GRAPH_ROOT,
    "val"
)

TEST_GRAPH_DIR = os.path.join(
    GRAPH_ROOT,
    "test"
)


# ============================================================
# CREATE GRAPH FOLDERS
# ============================================================

os.makedirs(
    TRAIN_GRAPH_DIR,
    exist_ok=True
)

os.makedirs(
    VAL_GRAPH_DIR,
    exist_ok=True
)

os.makedirs(
    TEST_GRAPH_DIR,
    exist_ok=True
)


# ============================================================
# LOAD TRAINING NORMALIZATION
# ============================================================

FEATURE_MEAN = np.load(
    os.path.join(
        PROCESSED_DIR,
        "feature_mean.npy"
    )
)

FEATURE_STD = np.load(
    os.path.join(
        PROCESSED_DIR,
        "feature_std.npy"
    )
)


# ============================================================
# BUILD ONE GRAPH
# ============================================================

def build_graph(
    filepath,
    label
):

    # --------------------------------------------------------
    # LOAD AUDIO
    # --------------------------------------------------------

    audio, sr = librosa.load(
        filepath,
        sr=SAMPLE_RATE,
        mono=True
    )

    audio = librosa.util.normalize(
        audio
    )

    audio = librosa.util.fix_length(
        audio,
        size=TRACK_SECONDS * SAMPLE_RATE
    )


    raw_node_features = []
    chroma_features = []


    # --------------------------------------------------------
    # EXTRACT 6 SEGMENT FEATURES
    # --------------------------------------------------------

    for segment_index in range(
        num_segments
    ):

        start = (
            segment_index
            * segment_length
        )

        end = (
            start
            + segment_length
        )

        segment = audio[start:end]


        # -----------------------
        # MFCC
        # -----------------------

        mfcc = librosa.feature.mfcc(
            y=segment,
            sr=sr,
            n_mfcc=N_MFCC
        )

        mfcc_mean = np.mean(
            mfcc,
            axis=1
        )


        # -----------------------
        # CHROMA
        # -----------------------

        chroma = librosa.feature.chroma_stft(
            y=segment,
            sr=sr
        )

        chroma_mean = np.mean(
            chroma,
            axis=1
        )


        # -----------------------
        # 32-D NODE FEATURE
        #
        # 20 MFCC + 12 CHROMA
        # -----------------------

        feature_vector = np.concatenate(
            [
                mfcc_mean,
                chroma_mean
            ]
        )


        raw_node_features.append(
            feature_vector
        )

        chroma_features.append(
            chroma_mean
        )


    raw_node_features = np.array(
        raw_node_features,
        dtype=np.float32
    )

    chroma_features = np.array(
        chroma_features,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # NORMALIZE NODE FEATURES
    #
    # IMPORTANT:
    # Training-set mean/std are used for train, validation
    # and test graphs.
    # --------------------------------------------------------

    normalized_features = (
        raw_node_features
        - FEATURE_MEAN
    ) / (
        FEATURE_STD
        + 1e-6
    )


    # --------------------------------------------------------
    # CREATE EDGES
    # --------------------------------------------------------

    edges = set()


    # --------------------------------------------------------
    # 1. TEMPORAL EDGES
    #
    # 0 <-> 1 <-> 2 <-> 3 <-> 4 <-> 5
    # --------------------------------------------------------

    for i in range(
        num_segments - 1
    ):

        edges.add(
            (i, i + 1)
        )

        edges.add(
            (i + 1, i)
        )


    # --------------------------------------------------------
    # 2. SIMILARITY EDGES
    # --------------------------------------------------------

    similarity_matrix = (
        cosine_similarity(
            chroma_features
        )
    )


    # Only non-adjacent segments.
    # Adjacent segments already have temporal edges.

    for i in range(
        num_segments
    ):

        for j in range(
            i + 2,
            num_segments
        ):

            if (
                similarity_matrix[i, j]
                > TAU
            ):

                edges.add(
                    (i, j)
                )

                edges.add(
                    (j, i)
                )


    # --------------------------------------------------------
    # CONVERT TO PyTORCH GEOMETRIC DATA
    # --------------------------------------------------------

    edge_list = sorted(
        list(edges)
    )

    edge_index = torch.tensor(
        edge_list,
        dtype=torch.long
    ).t().contiguous()


    x = torch.tensor(
        normalized_features,
        dtype=torch.float32
    )


    y = torch.tensor(
        label,
        dtype=torch.long
    )


    graph = Data(
        x=x,
        edge_index=edge_index,
        y=y
    )


    return graph


# ============================================================
# PROCESS ONE DATASET SPLIT
# ============================================================

def generate_split_graphs(
    dataframe,
    output_dir,
    split_name
):

    manifest = []
    failed = []

    edge_counts = []


    for _, row in tqdm(
        dataframe.iterrows(),
        total=len(dataframe),
        desc=f"Generating {split_name} graphs"
    ):

        filepath = row["filepath"]

        filename = row["filename"]

        genre = row["genre"]

        label = int(
            row["label"]
        )


        try:

            graph = build_graph(
                filepath,
                label
            )


            # Example:
            #
            # blues.00001.wav
            #
            # becomes
            #
            # blues.00001.pt

            graph_filename = (
                os.path.splitext(
                    filename
                )[0]
                + ".pt"
            )


            graph_path = os.path.join(
                output_dir,
                graph_filename
            )


            torch.save(
                graph,
                graph_path
            )


            edge_counts.append(
                graph.num_edges
            )


            manifest.append(
                {
                    "graph_file":
                        graph_filename,

                    "source_file":
                        filename,

                    "genre":
                        genre,

                    "label":
                        label,

                    "num_nodes":
                        graph.num_nodes,

                    "num_edges":
                        graph.num_edges,

                    "num_features":
                        graph.num_node_features
                }
            )


        except Exception as e:

            failed.append(
                {
                    "filepath":
                        filepath,

                    "filename":
                        filename,

                    "genre":
                        genre,

                    "error":
                        str(e)
                }
            )


    manifest_df = pd.DataFrame(
        manifest
    )


    manifest_path = os.path.join(
        PROCESSED_DIR,
        f"{split_name}_graph_manifest.csv"
    )


    manifest_df.to_csv(
        manifest_path,
        index=False
    )


    return (
        manifest_df,
        failed,
        edge_counts
    )


# ============================================================
# MAIN GRAPH GENERATION
# ============================================================

def main():

    # --------------------------------------------------------
    # LOAD SAME TRAIN / VAL / TEST SPLITS
    # --------------------------------------------------------

    train_df = pd.read_csv(
        os.path.join(
            SPLIT_DIR,
            "gtzan_train.csv"
        )
    )

    val_df = pd.read_csv(
        os.path.join(
            SPLIT_DIR,
            "gtzan_val.csv"
        )
    )

    test_df = pd.read_csv(
        os.path.join(
            SPLIT_DIR,
            "gtzan_test.csv"
        )
    )


    print(
        "Train:",
        len(train_df)
    )

    print(
        "Validation:",
        len(val_df)
    )

    print(
        "Test:",
        len(test_df)
    )

    print(
        "Feature mean:",
        FEATURE_MEAN.shape
    )

    print(
        "Feature std:",
        FEATURE_STD.shape
    )

    print(
        "TAU:",
        TAU
    )


    # ========================================================
    # GENERATE TRAIN GRAPHS
    # ========================================================

    train_manifest, train_failed, train_edges = (
        generate_split_graphs(
            train_df,
            TRAIN_GRAPH_DIR,
            "train"
        )
    )


    # ========================================================
    # GENERATE VALIDATION GRAPHS
    # ========================================================

    val_manifest, val_failed, val_edges = (
        generate_split_graphs(
            val_df,
            VAL_GRAPH_DIR,
            "val"
        )
    )


    # ========================================================
    # GENERATE TEST GRAPHS
    # ========================================================

    test_manifest, test_failed, test_edges = (
        generate_split_graphs(
            test_df,
            TEST_GRAPH_DIR,
            "test"
        )
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n===================================="
    )

    print(
        "GRAPH GENERATION SUMMARY"
    )

    print(
        "===================================="
    )


    print(
        "Train graphs:",
        len(train_manifest)
    )

    print(
        "Validation graphs:",
        len(val_manifest)
    )

    print(
        "Test graphs:",
        len(test_manifest)
    )


    print(
        "\nFailed:"
    )

    print(
        "Train:",
        len(train_failed)
    )

    print(
        "Validation:",
        len(val_failed)
    )

    print(
        "Test:",
        len(test_failed)
    )


    all_edges = (
        train_edges
        + val_edges
        + test_edges
    )


    print(
        "\nEdge statistics:"
    )

    print(
        "Minimum directed edges:",
        min(all_edges)
    )

    print(
        "Maximum directed edges:",
        max(all_edges)
    )

    print(
        "Mean directed edges:",
        round(
            float(
                np.mean(
                    all_edges
                )
            ),
            2
        )
    )


    # ========================================================
    # SAVE GRAPH GENERATION INFORMATION
    # ========================================================

    graph_info = {

        "sample_rate":
            SAMPLE_RATE,

        "track_seconds":
            TRACK_SECONDS,

        "segment_seconds":
            SEGMENT_SECONDS,

        "nodes_per_graph":
            num_segments,

        "mfcc_features":
            N_MFCC,

        "chroma_features":
            12,

        "node_feature_dimension":
            32,

        "similarity_metric":
            "cosine",

        "similarity_feature":
            "mean_chroma",

        "tau":
            TAU,

        "temporal_edges":
            "bidirectional",

        "similarity_edges":
            "bidirectional_non_adjacent",

        "train_graphs":
            len(
                train_manifest
            ),

        "validation_graphs":
            len(
                val_manifest
            ),

        "test_graphs":
            len(
                test_manifest
            ),

        "train_failures":
            train_failed,

        "validation_failures":
            val_failed,

        "test_failures":
            test_failed
    }


    with open(
        os.path.join(
            PROCESSED_DIR,
            "graph_generation_info.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            graph_info,
            f,
            indent=4
        )


    print(
        "\nSaved graph folders:"
    )

    print(
        TRAIN_GRAPH_DIR
    )

    print(
        VAL_GRAPH_DIR
    )

    print(
        TEST_GRAPH_DIR
    )


    print(
        "\nSaved manifests:"
    )

    print(
        os.path.join(
            PROCESSED_DIR,
            "train_graph_manifest.csv"
        )
    )

    print(
        os.path.join(
            PROCESSED_DIR,
            "val_graph_manifest.csv"
        )
    )

    print(
        os.path.join(
            PROCESSED_DIR,
            "test_graph_manifest.csv"
        )
    )


    print(
        "\nFULL GRAPH DATASET GENERATED!"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()