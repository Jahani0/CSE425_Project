from pathlib import Path

import pandas as pd


# ============================================================
# Paths
# ============================================================

MTAT_DIR = Path("/kaggle/working/magnatagatune")
REPO_DIR = Path("/kaggle/working/CSE425_Project")

ANNOTATIONS_PATH = MTAT_DIR / "annotations_final.csv"

SPLIT_DIR = REPO_DIR / "data/task3/splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = SPLIT_DIR / "mtat_split_manifest.csv"
FREQUENCY_PATH = SPLIT_DIR / "tag_frequencies_train.csv"


# Known unavailable/corrupted clips from the standard
# Musicnn MagnaTagATune partition.
BAD_CLIP_IDS = {
    "35644",
    "55753",
    "57881",
}


# ============================================================
# Standard MTAT split
# ============================================================

def get_mtat_split(mp3_path):
    """
    Standard MagnaTagATune folder partition:

        0-b -> train
        c   -> validation
        d-f -> test
    """

    path = str(mp3_path).replace("\\", "/").lstrip("/")

    folder = path.split("/")[0].lower()

    valid_folders = list("0123456789abcdef")

    if folder not in valid_folders:
        raise ValueError(
            f"Unexpected MagnaTagATune folder '{folder}' "
            f"from path: {mp3_path}"
        )

    folder_number = int(folder, 16)

    if folder_number < 12:
        return "train"

    if folder_number == 12:
        return "val"

    return "test"


# ============================================================
# Main preparation
# ============================================================

def main():

    print("Loading MagnaTagATune annotations...")

    annotations = pd.read_csv(
        ANNOTATIONS_PATH,
        sep=None,
        engine="python"
    )

    print("Original annotation shape:", annotations.shape)

    # --------------------------------------------------------
    # Identify tag columns
    # --------------------------------------------------------

    non_tag_columns = {
        "clip_id",
        "mp3_path",
    }

    tag_columns = [
        column
        for column in annotations.columns
        if column not in non_tag_columns
    ]

    print("Number of tag columns:", len(tag_columns))

    if len(tag_columns) != 188:
        raise ValueError(
            f"Expected 188 MTAT tags, found {len(tag_columns)}."
        )

    # --------------------------------------------------------
    # Remove known corrupted/missing clips
    # --------------------------------------------------------

    annotations["clip_id"] = (
        annotations["clip_id"]
        .astype(str)
    )

    before = len(annotations)

    annotations = annotations[
        ~annotations["clip_id"].isin(BAD_CLIP_IDS)
    ].copy()

    removed = before - len(annotations)

    print("Known bad clips removed:", removed)

    # --------------------------------------------------------
    # Assign standard split
    # --------------------------------------------------------

    annotations["split"] = (
        annotations["mp3_path"]
        .apply(get_mtat_split)
    )

    print("\nSTANDARD MTAT SPLIT COUNTS:")

    split_counts = (
        annotations["split"]
        .value_counts()
        .reindex(["train", "val", "test"])
    )

    print(split_counts)

    # --------------------------------------------------------
    # Save lightweight split manifest
    # --------------------------------------------------------

    manifest = annotations[
        [
            "clip_id",
            "mp3_path",
            "split",
        ]
    ].copy()

    manifest.to_csv(
        MANIFEST_PATH,
        index=False
    )

    print(
        "\nSaved split manifest:",
        MANIFEST_PATH
    )

    # --------------------------------------------------------
    # Training-only tag frequencies
    #
    # IMPORTANT:
    # We use TRAINING data only when deciding which labels
    # are frequent enough to use as Task 3 targets.
    # --------------------------------------------------------

    train_annotations = annotations[
        annotations["split"] == "train"
    ]

    tag_frequencies = (
        train_annotations[tag_columns]
        .sum(axis=0)
        .sort_values(ascending=False)
        .rename("train_count")
        .reset_index()
        .rename(columns={"index": "tag"})
    )

    tag_frequencies["train_prevalence"] = (
        tag_frequencies["train_count"]
        / len(train_annotations)
    )

    tag_frequencies.to_csv(
        FREQUENCY_PATH,
        index=False
    )

    print(
        "Saved training tag frequencies:",
        FREQUENCY_PATH
    )

    # --------------------------------------------------------
    # Display only top 50 to keep notebook output manageable
    # --------------------------------------------------------

    print("\nTOP 50 TAGS IN TRAINING DATA:\n")

    print(
        tag_frequencies.head(50).to_string(
            index=False
        )
    )

    print("\nPreparation completed successfully.")


if __name__ == "__main__":
    main()
