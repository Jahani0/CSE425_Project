import os
import subprocess
import urllib.request
from pathlib import Path


MTAT_DIR = Path("/kaggle/working/magnatagatune")

CSV_FILES = {
    "clip_info_final.csv":
        "https://mirg.city.ac.uk/datasets/magnatagatune/clip_info_final.csv",

    "annotations_final.csv":
        "https://mirg.city.ac.uk/datasets/magnatagatune/annotations_final.csv",
}

AUDIO_PARTS = [
    "https://mirg.city.ac.uk/datasets/magnatagatune/mp3.zip.001",
    "https://mirg.city.ac.uk/datasets/magnatagatune/mp3.zip.002",
    "https://mirg.city.ac.uk/datasets/magnatagatune/mp3.zip.003",
]


def main():
    MTAT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading metadata...")

    for filename, url in CSV_FILES.items():
        output = MTAT_DIR / filename

        if not output.exists():
            urllib.request.urlretrieve(url, output)

        print("Ready:", output)

    print("\nDownloading audio archive parts...")

    for url in AUDIO_PARTS:
        filename = url.split("/")[-1]
        output = MTAT_DIR / filename

        subprocess.run(
            [
                "wget",
                "-c",
                url,
                "-O",
                str(output)
            ],
            check=True
        )

    combined_zip = MTAT_DIR / "mp3.zip"

    print("\nCombining archive parts...")

    with open(combined_zip, "wb") as outfile:
        for i in range(1, 4):
            part = MTAT_DIR / f"mp3.zip.00{i}"

            with open(part, "rb") as infile:
                while True:
                    chunk = infile.read(1024 * 1024)

                    if not chunk:
                        break

                    outfile.write(chunk)

    size_gb = combined_zip.stat().st_size / (1024 ** 3)

    print(
        f"\nCombined ZIP ready: {combined_zip}"
    )
    print(
        f"Combined ZIP size: {size_gb:.2f} GB"
    )

    print("\nTesting ZIP integrity...")

    result = subprocess.run(
        ["unzip", "-t", str(combined_zip)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            "ZIP integrity test failed:\n" + result.stderr
        )

    print("ZIP integrity check passed.")

    print("\nMagnaTagATune download completed successfully.")


if __name__ == "__main__":
    main()
