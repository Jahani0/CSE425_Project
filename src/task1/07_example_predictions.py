import json
import random

import pandas as pd
import torch
from torch import nn


# ==================================================
# SETTINGS
# ==================================================

DEVICE = torch.device("cpu")

THRESHOLD = 0.72

NUM_EXAMPLES = 5

RANDOM_SEED = 42


# ==================================================
# MODEL
# ==================================================

class MusicTagClassifier(nn.Module):

    def __init__(
        self,
        input_size=768,
        num_labels=30
    ):

        super().__init__()

        self.classifier = nn.Linear(
            input_size,
            num_labels
        )

    def forward(self, x):

        return self.classifier(x)


# ==================================================
# LOAD MODEL
# ==================================================

model = MusicTagClassifier().to(DEVICE)

model.load_state_dict(
    torch.load(
        "results/task1/task1_best_classifier.pt",
        map_location=DEVICE
    )
)

model.eval()

print("Classifier loaded.")


# ==================================================
# LOAD TOP-30 TAG NAMES
# ==================================================

with open(
    "data/task1/musiccaps_top30_tags.json",
    "r",
    encoding="utf-8"
) as f:

    tag_names = json.load(f)


print("Number of tags:", len(tag_names))


# ==================================================
# LOAD TEST DATA
# ==================================================

test_df = pd.read_json(
    "data/task1/musiccaps_test.jsonl",
    lines=True
)

test_data = torch.load(
    "data/task1/test_embeddings.pt",
    map_location=DEVICE
)

X_test = test_data["embeddings"].float()

y_test = test_data["labels"].int()


# ==================================================
# GET PREDICTIONS
# ==================================================

with torch.no_grad():

    logits = model(X_test)

    probabilities = torch.sigmoid(
        logits
    )


# ==================================================
# SELECT 5 FIXED RANDOM EXAMPLES
# ==================================================

random.seed(RANDOM_SEED)

selected_indices = random.sample(
    range(len(test_df)),
    NUM_EXAMPLES
)


output_lines = []


# ==================================================
# DISPLAY EXAMPLES
# ==================================================

for example_number, index in enumerate(
    selected_indices,
    start=1
):

    caption = test_df.iloc[index]["caption"]

    true_vector = y_test[index]

    probability_vector = probabilities[index]


    # ----------------------------------------------
    # TRUE TAGS
    # ----------------------------------------------

    true_tags = []

    for i, value in enumerate(true_vector):

        if value.item() == 1:

            true_tags.append(
                tag_names[i]
            )


    # ----------------------------------------------
    # PREDICTED TAGS
    # ----------------------------------------------

    predicted_tags = []

    for i, probability in enumerate(
        probability_vector
    ):

        if probability.item() >= THRESHOLD:

            predicted_tags.append(
                (
                    tag_names[i],
                    probability.item()
                )
            )


    # Sort predictions by probability
    predicted_tags.sort(
        key=lambda x: x[1],
        reverse=True
    )


    print("\n")
    print("=" * 70)

    print(
        f"EXAMPLE {example_number}"
    )

    print("=" * 70)

    print("\nCaption:")

    print(caption)


    print("\nTrue Tags:")

    if true_tags:

        print(", ".join(true_tags))

    else:

        print("None")


    print("\nPredicted Tags:")

    if predicted_tags:

        for tag, probability in predicted_tags:

            print(
                f"- {tag}: "
                f"{probability:.3f}"
            )

    else:

        print(
            "No tag exceeded threshold."
        )


    # ----------------------------------------------
    # SAVE TEXT
    # ----------------------------------------------

    output_lines.append(
        f"EXAMPLE {example_number}\n"
    )

    output_lines.append(
        f"Caption:\n{caption}\n\n"
    )

    output_lines.append(
        "True Tags:\n"
        + ", ".join(true_tags)
        + "\n\n"
    )

    output_lines.append(
        "Predicted Tags:\n"
    )

    if predicted_tags:

        for tag, probability in predicted_tags:

            output_lines.append(
                f"- {tag}: "
                f"{probability:.3f}\n"
            )

    else:

        output_lines.append(
            "No tag exceeded threshold.\n"
        )

    output_lines.append(
        "\n" + "=" * 70 + "\n\n"
    )


# ==================================================
# SAVE RESULTS
# ==================================================

with open(
    "results/task1/task1_example_predictions.txt",
    "w",
    encoding="utf-8"
) as f:

    f.writelines(output_lines)


print("\n")
print(
    "Saved:"
)

print(
    "results/task1/task1_example_predictions.txt"
)
