from datasets import load_dataset
import ast
from collections import Counter
import pandas as pd

print("Loading MusicCaps...")

dataset = load_dataset("google/MusicCaps", split="train")

print("Dataset loaded.")
print("Number of samples:", len(dataset))

# Count all aspect/tag occurrences
tag_counter = Counter()

invalid_rows = 0

for sample in dataset:
    aspect_text = sample["aspect_list"]

    try:
        aspects = ast.literal_eval(aspect_text)

        if isinstance(aspects, list):
            tag_counter.update(aspects)
        else:
            invalid_rows += 1

    except (ValueError, SyntaxError):
        invalid_rows += 1


print("\nTotal unique aspects/tags:", len(tag_counter))
print("Rows that could not be parsed:", invalid_rows)

print("\n--- TOP 50 MOST COMMON TAGS ---")

for rank, (tag, count) in enumerate(tag_counter.most_common(50), start=1):
    print(f"{rank:2d}. {tag:<40} {count}")


# Save top 100 tags to CSV
top_100 = tag_counter.most_common(100)

df = pd.DataFrame(top_100, columns=["tag", "count"])

df.to_csv("results/task1/musiccaps_tag_frequencies.csv", index=False)

print("\nSaved tag frequency file:")
print("results/task1/musiccaps_tag_frequencies.csv")
