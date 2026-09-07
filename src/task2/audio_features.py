import os
import json

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tqdm.auto import tqdm


# ============================================================
# COMMON AUDIO SETTINGS
# ============================================================

SAMPLE_RATE = 22050
TRACK_SECONDS = 30


# ============================================================
# GRAPH FEATURE SETTINGS
# ============================================================

SEGMENT_SECONDS = 5
N_MFCC = 20

segment_length = SAMPLE_RATE * SEGMENT_SECONDS
num_segments = TRACK_SECONDS // SEGMENT_SECONDS


# ============================================================
# CNN LOG-MEL SETTINGS
# ============================================================

N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

TARGET_TIME_FRAMES = 256


# ============================================================
# LOCAL PROJECT PATHS
# ============================================================

TASK2_PROCESSED_DIR = "data/task2/processed"

CNN_ROOT = os.path.join(
    TASK2_PROCESSED_DIR,
    "cnn"
)

TRAIN_MEL_DIR = os.path.join(
    CNN_ROOT,
    "train"
)

VAL_MEL_DIR = os.path.join(
    CNN_ROOT,
    "val"
)

TEST_MEL_DIR = os.path.join(
    CNN_ROOT,
    "test"
)


# ============================================================
# CREATE REQUIRED FOLDERS
# ============================================================

os.makedirs(
    TASK2_PROCESSED_DIR,
    exist_ok=True
)

for folder in [
    CNN_ROOT,
    TRAIN_MEL_DIR,
    VAL_MEL_DIR,
    TEST_MEL_DIR
]:
    os.makedirs(
        folder,
        exist_ok=True
    )


# ============================================================
# GRAPH NODE FEATURE EXTRACTION
#
# Same feature extraction used in the Kaggle notebook:
#
# 20 MFCC
# +
# 12 chroma
# =
# 32-dimensional node feature
# ============================================================

def extract_node_features(filepath):

    audio, sr = librosa.load(
        filepath,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Same normalization used for graph preprocessing
    # in the notebook.
    audio = librosa.util.normalize(
        audio
    )

    # Force every track to exactly 30 seconds.
    audio = librosa.util.fix_length(
        audio,
        size=TRACK_SECONDS * SAMPLE_RATE
    )

    node_features = []


    # --------------------------------------------------------
    # Split 30-second track into six 5-second segments.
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

        segment = audio[
            start:end
        ]


        # ----------------------------------------------------
        # 20 MFCC FEATURES
        # ----------------------------------------------------

        mfcc = librosa.feature.mfcc(
            y=segment,
            sr=sr,
            n_mfcc=N_MFCC
        )

        mfcc_mean = np.mean(
            mfcc,
            axis=1
        )


        # ----------------------------------------------------
        # 12 CHROMA FEATURES
        # ----------------------------------------------------

        chroma = librosa.feature.chroma_stft(
            y=segment,
            sr=sr
        )

        chroma_mean = np.mean(
            chroma,
            axis=1
        )


        # ----------------------------------------------------
        # COMBINE:
        #
        # 20 MFCC + 12 chroma = 32 dimensions
        # ----------------------------------------------------

        feature_vector = np.concatenate(
            [
                mfcc_mean,
                chroma_mean
            ]
        )


        node_features.append(
            feature_vector
        )


    return np.array(
        node_features,
        dtype=np.float32
    )


# ============================================================
# TRAINING-ONLY FEATURE NORMALIZATION
#
# This is the same normalization procedure used in the
# notebook before full graph generation.
#
# IMPORTANT:
# Mean/std are calculated from TRAINING tracks only.
# Validation/test data do NOT contribute.
# ============================================================

def compute_training_normalization(
    train_df,
    output_dir=TASK2_PROCESSED_DIR
):

    all_train_nodes = []

    normalization_failures = []


    for _, row in tqdm(
        train_df.iterrows(),
        total=len(train_df),
        desc="Computing training normalization"
    ):

        filepath = row["filepath"]


        try:

            features = extract_node_features(
                filepath
            )

            all_train_nodes.append(
                features
            )


        except Exception as e:

            normalization_failures.append(
                {
                    "filepath":
                        filepath,

                    "error":
                        str(e)
                }
            )


    # --------------------------------------------------------
    # Combine all segment nodes from all valid training tracks.
    # --------------------------------------------------------

    all_train_nodes = np.concatenate(
        all_train_nodes,
        axis=0
    )


    # --------------------------------------------------------
    # GLOBAL TRAINING MEAN / STD
    # --------------------------------------------------------

    feature_mean = all_train_nodes.mean(
        axis=0
    )

    feature_std = all_train_nodes.std(
        axis=0
    )


    # Same numerical safeguard used in notebook.
    feature_std = np.where(
        feature_std < 1e-6,
        1.0,
        feature_std
    )


    print(
        "\nAll training node features:"
    )

    print(
        all_train_nodes.shape
    )


    print(
        "\nFeature mean shape:"
    )

    print(
        feature_mean.shape
    )


    print(
        "\nFeature std shape:"
    )

    print(
        feature_std.shape
    )


    print(
        "\nFailed files:"
    )

    print(
        len(
            normalization_failures
        )
    )


    for item in normalization_failures:

        print(
            item["filepath"]
        )


    # --------------------------------------------------------
    # SAVE NORMALIZATION FILES
    # --------------------------------------------------------

    os.makedirs(
        output_dir,
        exist_ok=True
    )


    np.save(
        os.path.join(
            output_dir,
            "feature_mean.npy"
        ),
        feature_mean
    )


    np.save(
        os.path.join(
            output_dir,
            "feature_std.npy"
        ),
        feature_std
    )


    with open(
        os.path.join(
            output_dir,
            "normalization_info.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "estimated_from":
                    "training_split_only",

                "feature_dimension":
                    32,

                "mfcc_features":
                    20,

                "chroma_features":
                    12,

                "failed_files":
                    normalization_failures
            },
            f,
            indent=4
        )


    print(
        "\nNormalization files "
        "saved successfully."
    )


    return (
        feature_mean,
        feature_std,
        normalization_failures
    )


# ============================================================
# CNN LOG-MEL EXTRACTION
#
# Same CNN preprocessing used in Version 4 notebook.
#
# Output:
# 128 x 256 normalized log-mel spectrogram
# ============================================================

def create_logmel(filepath):

    audio, sr = librosa.load(
        filepath,
        sr=SAMPLE_RATE,
        mono=True
    )


    # --------------------------------------------------------
    # Force exactly 30 seconds.
    #
    # NOTE:
    # Unlike graph preprocessing, the CNN notebook did NOT
    # call librosa.util.normalize(audio) here.
    # We preserve that behavior exactly.
    # --------------------------------------------------------

    audio = librosa.util.fix_length(
        audio,
        size=TRACK_SECONDS * SAMPLE_RATE
    )


    # --------------------------------------------------------
    # 128-BIN MEL SPECTROGRAM
    # --------------------------------------------------------

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )


    # --------------------------------------------------------
    # POWER -> DECIBELS
    # --------------------------------------------------------

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )


    # --------------------------------------------------------
    # PER-TRACK NORMALIZATION
    # --------------------------------------------------------

    logmel = (
        logmel
        - logmel.mean()
    ) / (
        logmel.std()
        + 1e-6
    )


    # --------------------------------------------------------
    # RESIZE TIME AXIS
    #
    # Original mel-frequency dimension remains 128.
    # Final shape = 128 x 256
    # --------------------------------------------------------

    tensor = torch.tensor(
        logmel,
        dtype=torch.float32
    )

    tensor = tensor.unsqueeze(
        0
    ).unsqueeze(
        0
    )


    tensor = F.interpolate(
        tensor,
        size=(
            N_MELS,
            TARGET_TIME_FRAMES
        ),
        mode="bilinear",
        align_corners=False
    )


    return tensor.squeeze().numpy()


# ============================================================
# GENERATE LOG-MEL FILES FOR ONE DATASET SPLIT
#
# Same generation logic used in the Version 4 notebook.
# ============================================================

def generate_mels(
    dataframe,
    output_dir,
    split_name,
    manifest_dir=CNN_ROOT
):

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    os.makedirs(
        manifest_dir,
        exist_ok=True
    )


    manifest = []

    failures = []


    for _, row in tqdm(
        dataframe.iterrows(),
        total=len(dataframe),
        desc=f"Generating {split_name} log-mels"
    ):

        try:

            logmel = create_logmel(
                row["filepath"]
            )


            output_name = (
                os.path.splitext(
                    row["filename"]
                )[0]
                + ".npy"
            )


            output_path = os.path.join(
                output_dir,
                output_name
            )


            np.save(
                output_path,
                logmel.astype(
                    np.float32
                )
            )


            manifest.append(
                {
                    "mel_file":
                        output_name,

                    "source_file":
                        row["filename"],

                    "genre":
                        row["genre"],

                    "label":
                        int(
                            row["label"]
                        )
                }
            )


        except Exception as e:

            failures.append(
                {
                    "filepath":
                        row["filepath"],

                    "error":
                        str(e)
                }
            )


    manifest_df = pd.DataFrame(
        manifest
    )


    manifest_path = os.path.join(
        manifest_dir,
        f"{split_name}_mel_manifest.csv"
    )


    manifest_df.to_csv(
        manifest_path,
        index=False
    )


    return (
        manifest_df,
        failures
    )