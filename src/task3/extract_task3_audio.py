from pathlib import Path
import shutil
import zipfile

import pandas as pd


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path("/kaggle/working/CSE425_Project")

DATASET_PATH = (
    REPO_DIR
    / "data/task3/task3_dataset.csv"
)

ZIP_PATH = Path(
    "/kaggle/working/magnatagatune/mp3.zip"
)

AUDIO_DIR = (
    REPO_DIR
    / "data/task3/audio"
)

MANIFEST_PATH = (
    REPO_DIR
    / "data/task3/task3_audio_manifest.csv"
)


# ============================================================
# Path normalization
# ============================================================

def normalize_path(path):
    """
    Normalize paths so the CSV path and ZIP member path
    can be matched safely.
    """

    return (
        str(path)
        .replace("\\", "/")
        .lstrip("./")
        .lstrip("/")
    )


# ============================================================
# Main
# ============================================================

def main():

    print("Loading Task 3 dataset...")

    dataset = pd.read_csv(
        DATASET_PATH,
        dtype={"clip_id": str}
    )

    print(
        "Required Task 3 clips:",
        len(dataset)
    )

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Missing MTAT ZIP: {ZIP_PATH}"
        )

    AUDIO_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Open archive and build member lookup
    # --------------------------------------------------------

    print("Reading MTAT ZIP index...")

    with zipfile.ZipFile(
        ZIP_PATH,
        "r"
    ) as archive:

        zip_lookup = {
            normalize_path(name): name
            for name in archive.namelist()
            if not name.endswith("/")
        }

        print(
            "Files found inside ZIP:",
            len(zip_lookup)
        )

        # ----------------------------------------------------
        # Match requested Task 3 paths
        # ----------------------------------------------------

        missing = []

        extraction_records = []

        already_exists = 0
        extracted = 0

        total = len(dataset)

        print(
            "\nExtracting only Task 3 clips..."
        )

        for index, row in dataset.iterrows():

            requested_path = normalize_path(
                row["mp3_path"]
            )

            archive_member = zip_lookup.get(
                requested_path
            )

            if archive_member is None:
                missing.append(
                    (
                        row["clip_id"],
                        requested_path
                    )
                )
                continue

            output_path = (
                AUDIO_DIR
                / requested_path
            )

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            if output_path.exists():
                already_exists += 1

            else:

                with archive.open(
                    archive_member
                ) as source:

                    with open(
                        output_path,
                        "wb"
                    ) as destination:

                        shutil.copyfileobj(
                            source,
                            destination
                        )

                extracted += 1

            extraction_records.append(
                {
                    "clip_id": row["clip_id"],
                    "mp3_path": requested_path,
                    "split": row["split"],
                    "audio_relpath": requested_path,
                }
            )

            processed = (
                extracted
                + already_exists
            )

            if (
                processed % 1000 == 0
                or processed == total
            ):
                print(
                    f"Ready: {processed}/{total}"
                )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print("\nEXTRACTION SUMMARY")
    print("==================")

    print(
        "Newly extracted:",
        extracted
    )

    print(
        "Already existed:",
        already_exists
    )

    print(
        "Missing from ZIP:",
        len(missing)
    )

    if missing:

        print(
            "\nFirst missing examples:"
        )

        for item in missing[:10]:
            print(item)

        raise RuntimeError(
            f"{len(missing)} required clips "
            "could not be found in the ZIP."
        )

    manifest = pd.DataFrame(
        extraction_records
    )

    manifest.to_csv(
        MANIFEST_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Final file verification
    # --------------------------------------------------------

    existing_files = sum(
        1
        for path in AUDIO_DIR.rglob("*.mp3")
        if path.is_file()
    )

    print(
        "MP3 files present:",
        existing_files
    )

    print(
        "Expected files:",
        len(dataset)
    )

    if existing_files != len(dataset):
        raise RuntimeError(
            "Extracted MP3 count does not "
            "match Task 3 dataset count."
        )

    print(
        "\nSaved manifest:",
        MANIFEST_PATH
    )

    print(
        "\nTask 3 audio extraction "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
