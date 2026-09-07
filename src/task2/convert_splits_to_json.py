import pandas as pd
from pathlib import Path

SPLIT_DIR = Path("data/task2/splits")

files = [
    "gtzan_train.csv",
    "gtzan_val.csv",
    "gtzan_test.csv",
]

for filename in files:
    csv_path = SPLIT_DIR / filename
    json_path = csv_path.with_suffix(".json")

    df = pd.read_csv(csv_path)

    df.to_json(
        json_path,
        orient="records",
        indent=2
    )

    print(f"Created: {json_path}")