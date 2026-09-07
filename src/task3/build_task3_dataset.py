from pathlib import Path
import json

import pandas as pd


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path("/kaggle/working/CSE425_Project")
MTAT_DIR = Path("/kaggle/working/magnatagatune")

ANNOTATIONS_PATH = MTAT_DIR / "annotations_final.csv"

SPLIT_MANIFEST_PATH = (
    REPO_DIR
    / "data/task3/splits/mtat_split_manifest.csv"
)

OUTPUT_DIR = REPO_DIR / "data/task3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Task 3 target labels
# ============================================================

GENRE_TARGETS = [
    "classical",
    "techno",
    "electronic",
    "rock",
    "ambient",
    "opera",
    "pop",
    "new age",
    "dance",
    "country",
    "metal",
]

MOOD_TARGETS = [
    "slow",
    "fast",
    "quiet",
    "loud",
    "soft",
    "weird",
]

TARGET_TAGS = GENRE_TARGETS + MOOD_TARGETS


# ============================================================
# Leakage protection
# ============================================================

# Any text tag containing one of these terms is excluded from
# BERT input because it overlaps semantically with a target.
#
# Examples:
# rock -> hard rock, soft rock, not rock
# jazz -> jazzy
# electronic -> electronica
# classical -> classical guitar, not classical
# metal -> heavy metal

LEAKAGE_TERMS = [
    "classical",
    "techno",
    "electronic",
    "electronica",
    "rock",
    "ambient",
    "opera",
    "pop",
    "new age",
    "dance",
    "country",
    "jazz",
    "jazzy",
    "metal",
    "slow",
    "fast",
    "quiet",
    "loud",
    "soft",
    "weird",
    "upbeat",
    "dark",
]


BAD_CLIP_IDS = {
    "35644",
    "55753",
    "57881",
}


# ============================================================
# Helper functions
# ============================================================

def is_leakage_tag(tag):
    tag_lower = str(tag).lower()

    return any(
        term in tag_lower
        for term in LEAKAGE_TERMS
    )


def build_text(row, text_columns):
    """
    Convert remaining positive semantic tags into a short
    natural text sequence for BERT.

    Example:
        guitar drums female singing acoustic vocals
    """

    active_tags = [
        tag
        for tag in text_columns
        if row[tag] == 1
    ]

    if not active_tags:
        return "music"

    return " ".join(active_tags)


# ============================================================
# Main
# ============================================================

def main():

    print("Loading annotations...")

    annotations = pd.read_csv(
        ANNOTATIONS_PATH,
        sep=None,
        engine="python"
    )

    manifest = pd.read_csv(
        SPLIT_MANIFEST_PATH,
        dtype={"clip_id": str}
    )

    annotations["clip_id"] = (
        annotations["clip_id"]
        .astype(str)
    )

    annotations = annotations[
        ~annotations["clip_id"].isin(BAD_CLIP_IDS)
    ].copy()

    print(
        "Usable annotation rows:",
        len(annotations)
    )

    # --------------------------------------------------------
    # Validate target labels
    # --------------------------------------------------------

    missing_targets = [
        tag
        for tag in TARGET_TAGS
        if tag not in annotations.columns
    ]

    if missing_targets:
        raise ValueError(
            f"Missing target tags: {missing_targets}"
        )

    print(
        "Number of target labels:",
        len(TARGET_TAGS)
    )

    print(
        "Genre targets:",
        len(GENRE_TARGETS)
    )

    print(
        "Mood/context targets:",
        len(MOOD_TARGETS)
    )

    # --------------------------------------------------------
    # Determine available tag columns
    # --------------------------------------------------------

    all_tag_columns = [
        column
        for column in annotations.columns
        if column not in {
            "clip_id",
            "mp3_path",
        }
    ]

    # --------------------------------------------------------
    # Build leakage-safe BERT tag vocabulary
    # --------------------------------------------------------

    text_columns = [
        tag
        for tag in all_tag_columns
        if (
            tag not in TARGET_TAGS
            and not is_leakage_tag(tag)
        )
    ]

    print(
        "Leakage-safe BERT tag vocabulary:",
        len(text_columns)
    )

    # --------------------------------------------------------
    # Join official split
    # --------------------------------------------------------

    dataset = annotations.merge(
        manifest[
            [
                "clip_id",
                "split",
            ]
        ],
        on="clip_id",
        how="inner",
        validate="one_to_one"
    )

    if len(dataset) != len(annotations):
        raise ValueError(
            "Split manifest and annotations do not align."
        )

    # --------------------------------------------------------
    # Create BERT text
    # --------------------------------------------------------

    print(
        "Building leakage-safe BERT text..."
    )

    dataset["text"] = dataset.apply(
        lambda row: build_text(
            row,
            text_columns
        ),
        axis=1
    )

    # --------------------------------------------------------
    # Remove clips with no usable semantic text
    # --------------------------------------------------------

    before_text_filter = len(dataset)

    dataset = dataset[
        dataset["text"] != "music"
    ].copy()

    print(
        "Removed clips with no usable BERT text:",
        before_text_filter - len(dataset)
    )

    print(
        "Final paired clips:",
        len(dataset)
    )

    print("\nFINAL SPLIT COUNTS:")
    print(
        dataset["split"]
        .value_counts()
        .reindex(["train", "val", "test"])
    )

    # --------------------------------------------------------
    # Keep only necessary columns
    # --------------------------------------------------------

    output_columns = [
        "clip_id",
        "mp3_path",
        "split",
        "text",
    ] + TARGET_TAGS

    dataset = dataset[
        output_columns
    ].copy()

    # --------------------------------------------------------
    # Save full paired dataset
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR
        / "task3_dataset.csv"
    )

    dataset.to_csv(
        output_path,
        index=False
    )

    # --------------------------------------------------------
    # Save target configuration
    # --------------------------------------------------------

    config = {
        "genre_targets": GENRE_TARGETS,
        "mood_targets": MOOD_TARGETS,
        "target_tags": TARGET_TAGS,
        "num_targets": len(TARGET_TAGS),
        "bert_text_tag_count": len(text_columns),
        "bert_text_tags": text_columns,
    }

    config_path = (
        OUTPUT_DIR
        / "task3_label_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            config,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # Report target support by split
    # --------------------------------------------------------

    print("\nTARGET POSITIVE COUNTS BY SPLIT:\n")

    for split in [
        "train",
        "val",
        "test",
    ]:

        split_df = dataset[
            dataset["split"] == split
        ]

        counts = (
            split_df[TARGET_TAGS]
            .sum()
            .astype(int)
        )

        print(
            f"\n--- {split.upper()} "
            f"({len(split_df)} clips) ---"
        )

        print(
            counts.to_string()
        )

    # --------------------------------------------------------
    # Text statistics
    # --------------------------------------------------------

    word_counts = (
        dataset["text"]
        .str.split()
        .str.len()
    )

    empty_proxy = (
        dataset["text"] == "music"
    ).sum()

    print("\nTEXT STATISTICS:")

    print(
        "Mean words:",
        round(word_counts.mean(), 2)
    )

    print(
        "Median words:",
        round(word_counts.median(), 2)
    )

    print(
        "Max words:",
        word_counts.max()
    )

    print(
        "Rows with no usable semantic tag:",
        empty_proxy
    )

    print("\nExample BERT inputs:\n")

    for text in dataset["text"].head(10):
        print("-", text)

    print("\nSaved:")
    print(output_path)
    print(config_path)

    print(
        "\nTask 3 paired dataset "
        "built successfully."
    )


if __name__ == "__main__":
    main()
