from datasets import load_dataset
import ast
from collections import Counter
import pandas as pd
import json
from sklearn.model_selection import train_test_split


# -----------------------------
# SETTINGS
# -----------------------------

TOP_K = 30
RANDOM_SEED = 42


print("Loading MusicCaps...")

dataset = load_dataset("google/MusicCaps", split="train")

print("Number of original samples:", len(dataset))


# -----------------------------
# 1. COUNT ALL TAGS
# -----------------------------

tag_counter = Counter()
parsed_rows = []

for sample in dataset:

    caption = sample["caption"]

    try:
        aspects = ast.literal_eval(sample["aspect_list"])
    except (ValueError, SyntaxError):
        continue

    if not isinstance(aspects, list):
        continue

    tag_counter.update(aspects)

    parsed_rows.append({
        "caption": caption,
        "aspects": aspects
    })


# -----------------------------
# 2. SELECT TOP 30 TAGS
# -----------------------------

top_tags = [
    tag
    for tag, count in tag_counter.most_common(TOP_K)
]

print("\nSelected Top", TOP_K, "tags:")

for i, tag in enumerate(top_tags, start=1):
    print(f"{i:2d}. {tag}")


# -----------------------------
# 3. CREATE MULTI-HOT LABELS
# -----------------------------

processed_rows = []

for row in parsed_rows:

    caption = row["caption"]
    aspects = row["aspects"]

    labels = []

    for tag in top_tags:

        if tag in aspects:
            labels.append(1)
        else:
            labels.append(0)

    # Keep only samples containing at least
    # one of our selected Top-30 tags
    if sum(labels) > 0:

        processed_rows.append({
            "caption": caption,
            "labels": labels
        })


print("\nSamples after Top-30 filtering:",
      len(processed_rows))


# -----------------------------
# 4. CREATE DATAFRAME
# -----------------------------

df = pd.DataFrame(processed_rows)

print("\nExample processed sample:")

print("Caption:")
print(df.iloc[0]["caption"])

print("\nLabel vector:")
print(df.iloc[0]["labels"])


# -----------------------------
# 5. TRAIN / VALIDATION / TEST
# -----------------------------

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_SEED,
    shuffle=True
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    shuffle=True
)


print("\nDataset split sizes:")

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# -----------------------------
# 6. SAVE FILES
# -----------------------------

train_df.to_json(
    "data/task1/musiccaps_train.jsonl",
    orient="records",
    lines=True
)

val_df.to_json(
    "data/task1/musiccaps_val.jsonl",
    orient="records",
    lines=True
)

test_df.to_json(
    "data/task1/musiccaps_test.jsonl",
    orient="records",
    lines=True
)


with open(
    "data/task1/musiccaps_top30_tags.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        top_tags,
        f,
        indent=4,
        ensure_ascii=False
    )


print("\nFiles saved successfully:")

print("data/task1/musiccaps_train.jsonl")
print("data/task1/musiccaps_val.jsonl")
print("data/task1/musiccaps_test.jsonl")
print("data/task1/musiccaps_top30_tags.json")
