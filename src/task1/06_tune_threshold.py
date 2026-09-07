import json

import matplotlib.pyplot as plt
import pandas as pd
import torch

from sklearn.metrics import f1_score
from torch import nn


# ==================================================
# SETTINGS
# ==================================================

DEVICE = torch.device("cpu")

THRESHOLDS = [
    0.60,
    0.65,
    0.70,
    0.72,
    0.74,
    0.76,
    0.78,
    0.80,
    0.82,
    0.84,
    0.86,
    0.88,
    0.90
]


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


model = MusicTagClassifier().to(DEVICE)


# ==================================================
# LOAD BEST TRAINED CLASSIFIER
# ==================================================

model.load_state_dict(
    torch.load(
        "results/task1/task1_best_classifier.pt",
        map_location=DEVICE
    )
)

model.eval()

print("Best frozen-BERT classifier loaded.")


# ==================================================
# LOAD VALIDATION + TEST EMBEDDINGS
# ==================================================

val_data = torch.load(
    "data/task1/val_embeddings.pt",
    map_location=DEVICE
)

test_data = torch.load(
    "data/task1/test_embeddings.pt",
    map_location=DEVICE
)


X_val = val_data["embeddings"].float()
y_val = val_data["labels"].int()

X_test = test_data["embeddings"].float()
y_test = test_data["labels"].int()


# ==================================================
# GET MODEL PROBABILITIES
# ==================================================

with torch.no_grad():

    val_logits = model(X_val)

    val_probabilities = torch.sigmoid(
        val_logits
    )


val_probabilities = (
    val_probabilities.cpu().numpy()
)

y_val_numpy = y_val.cpu().numpy()


# ==================================================
# SEARCH VALIDATION THRESHOLD
# ==================================================

results = []


print("\nValidation threshold search:\n")


best_threshold = None
best_macro_f1 = -1


for threshold in THRESHOLDS:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)


    macro_f1 = f1_score(
        y_val_numpy,
        predictions,
        average="macro",
        zero_division=0
    )


    micro_f1 = f1_score(
        y_val_numpy,
        predictions,
        average="micro",
        zero_division=0
    )


    print(
        f"Threshold: {threshold:.2f} | "
        f"Macro-F1: {macro_f1:.4f} | "
        f"Micro-F1: {micro_f1:.4f}"
    )


    results.append(
        {
            "threshold": threshold,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1
        }
    )


    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1
        best_threshold = threshold


print("\n====================================")
print("BEST VALIDATION THRESHOLD")
print("====================================")

print(
    f"Threshold: {best_threshold:.2f}"
)

print(
    f"Validation Macro-F1: {best_macro_f1:.4f}"
)


# ==================================================
# FINAL TEST USING CHOSEN THRESHOLD
# ==================================================

with torch.no_grad():

    test_logits = model(X_test)

    test_probabilities = torch.sigmoid(
        test_logits
    )


test_predictions = (
    test_probabilities.cpu().numpy()
    >= best_threshold
).astype(int)


y_test_numpy = y_test.cpu().numpy()


test_macro_f1 = f1_score(
    y_test_numpy,
    test_predictions,
    average="macro",
    zero_division=0
)


test_micro_f1 = f1_score(
    y_test_numpy,
    test_predictions,
    average="micro",
    zero_division=0
)


print("\n====================================")
print("FINAL TEST RESULTS")
print("WITH TUNED THRESHOLD")
print("====================================")

print(
    f"Threshold:     {best_threshold:.2f}"
)

print(
    f"Test Macro-F1: {test_macro_f1:.4f}"
)

print(
    f"Test Micro-F1: {test_micro_f1:.4f}"
)


# ==================================================
# SAVE TABLE
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/task1/task1_threshold_search.csv",
    index=False
)


# ==================================================
# SAVE THRESHOLD PLOT
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(
    results_df["threshold"],
    results_df["macro_f1"],
    marker="o",
    label="Macro-F1"
)

plt.plot(
    results_df["threshold"],
    results_df["micro_f1"],
    marker="o",
    label="Micro-F1"
)

plt.xlabel("Decision Threshold")
plt.ylabel("F1 Score")

plt.title(
    "Task 1: Validation F1 vs Decision Threshold"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/task1/task1_threshold_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# SAVE FINAL RESULTS
# ==================================================

final_results = {

    "best_validation_threshold":
        best_threshold,

    "best_validation_macro_f1":
        best_macro_f1,

    "test_macro_f1":
        test_macro_f1,

    "test_micro_f1":
        test_micro_f1
}


with open(
    "results/task1/task1_tuned_metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        final_results,
        f,
        indent=4
    )


print("\nSaved:")

print(
    "results/task1/task1_threshold_search.csv"
)

print(
    "results/task1/task1_threshold_curve.png"
)

print(
    "results/task1/task1_tuned_metrics.json"
)
