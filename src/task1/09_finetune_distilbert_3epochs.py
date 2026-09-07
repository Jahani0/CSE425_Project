import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


# ==================================================
# SETTINGS
# ==================================================

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 96

BATCH_SIZE = 8

EPOCHS = 3

BERT_LEARNING_RATE = 1e-5

HEAD_LEARNING_RATE = 5e-4

DEVICE = torch.device("cpu")

RANDOM_SEED = 42


torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


print("Using device:", DEVICE)


# ==================================================
# LOAD DATA
# ==================================================

print("\nLoading MusicCaps prepared datasets...")

train_df = pd.read_json(
    "data/task1/musiccaps_train.jsonl",
    lines=True
)

val_df = pd.read_json(
    "data/task1/musiccaps_val.jsonl",
    lines=True
)

test_df = pd.read_json(
    "data/task1/musiccaps_test.jsonl",
    lines=True
)


print("Train samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))


# ==================================================
# TOKENIZER
# ==================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


def tokenize_dataframe(df):

    encoded = tokenizer(
        df["caption"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    labels = torch.tensor(
        df["labels"].tolist(),
        dtype=torch.float32
    )

    return (
        encoded["input_ids"],
        encoded["attention_mask"],
        labels
    )


print("\nTokenizing train set...")

train_input_ids, train_attention_mask, y_train = (
    tokenize_dataframe(train_df)
)

print("Tokenizing validation set...")

val_input_ids, val_attention_mask, y_val = (
    tokenize_dataframe(val_df)
)

print("Tokenizing test set...")

test_input_ids, test_attention_mask, y_test = (
    tokenize_dataframe(test_df)
)


# ==================================================
# DATASETS + DATALOADERS
# ==================================================

train_dataset = TensorDataset(
    train_input_ids,
    train_attention_mask,
    y_train
)

val_dataset = TensorDataset(
    val_input_ids,
    val_attention_mask,
    y_val
)

test_dataset = TensorDataset(
    test_input_ids,
    test_attention_mask,
    y_test
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==================================================
# MODEL
# ==================================================

class FineTunedMusicTagModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.bert = AutoModel.from_pretrained(
            MODEL_NAME
        )

        # ------------------------------------------
        # Freeze complete DistilBERT first
        # ------------------------------------------

        for param in self.bert.parameters():

            param.requires_grad = False


        # ------------------------------------------
        # Unfreeze ONLY last transformer layer
        # ------------------------------------------

        for param in (
            self.bert.transformer.layer[-1]
            .parameters()
        ):

            param.requires_grad = True


        # ------------------------------------------
        # Classification head
        # ------------------------------------------

        self.classifier = nn.Linear(
            768,
            30
        )


    def forward(
        self,
        input_ids,
        attention_mask
    ):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # First-token representation
        text_embedding = (
            outputs.last_hidden_state[:, 0, :]
        )

        logits = self.classifier(
            text_embedding
        )

        return logits


model = FineTunedMusicTagModel().to(
    DEVICE
)


# ==================================================
# SHOW TRAINABLE PARAMETERS
# ==================================================

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


print("\nTotal parameters:")
print(f"{total_params:,}")

print("\nTrainable parameters:")
print(f"{trainable_params:,}")

print(
    "\nPercentage trainable:"
)

print(
    f"{100 * trainable_params / total_params:.2f}%"
)


# ==================================================
# CLASS IMBALANCE
# ==================================================

positive_counts = y_train.sum(
    dim=0
)

negative_counts = (
    y_train.shape[0]
    - positive_counts
)

pos_weight = (
    negative_counts
    /
    (positive_counts + 1e-8)
)

pos_weight = pos_weight.to(
    DEVICE
)


criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# ==================================================
# OPTIMIZER
# ==================================================

optimizer = torch.optim.AdamW(

    [
        {
            "params":
                model.bert
                .transformer
                .layer[-1]
                .parameters(),

            "lr":
                BERT_LEARNING_RATE
        },

        {
            "params":
                model.classifier.parameters(),

            "lr":
                HEAD_LEARNING_RATE
        }
    ]
)


# ==================================================
# EVALUATION
# ==================================================

def evaluate(
    data_loader,
    threshold=0.5
):

    model.eval()

    total_loss = 0.0

    all_labels = []
    all_probabilities = []


    with torch.no_grad():

        for (
            input_ids,
            attention_mask,
            labels
        ) in data_loader:

            input_ids = input_ids.to(
                DEVICE
            )

            attention_mask = (
                attention_mask.to(
                    DEVICE
                )
            )

            labels = labels.to(
                DEVICE
            )


            logits = model(
                input_ids,
                attention_mask
            )


            loss = criterion(
                logits,
                labels
            )


            total_loss += (
                loss.item()
                * input_ids.size(0)
            )


            probabilities = torch.sigmoid(
                logits
            )


            all_labels.append(
                labels.cpu()
            )

            all_probabilities.append(
                probabilities.cpu()
            )


    all_labels = torch.cat(
        all_labels,
        dim=0
    ).numpy()


    all_probabilities = torch.cat(
        all_probabilities,
        dim=0
    ).numpy()


    predictions = (
        all_probabilities
        >= threshold
    ).astype(int)


    macro_f1 = f1_score(
        all_labels,
        predictions,
        average="macro",
        zero_division=0
    )


    micro_f1 = f1_score(
        all_labels,
        predictions,
        average="micro",
        zero_division=0
    )


    avg_loss = (
        total_loss
        /
        len(data_loader.dataset)
    )


    return (
        avg_loss,
        macro_f1,
        micro_f1,
        all_labels,
        all_probabilities
    )


# ==================================================
# TRAIN
# ==================================================

history = []

best_macro_f1 = -1.0


print("\n======================================")
print("STARTING LIGHTWEIGHT BERT FINE-TUNING")
print("======================================\n")


for epoch in range(
    1,
    EPOCHS + 1
):

    model.train()

    total_train_loss = 0.0


    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{EPOCHS}"
    )


    for (
        input_ids,
        attention_mask,
        labels
    ) in progress_bar:

        input_ids = input_ids.to(
            DEVICE
        )

        attention_mask = (
            attention_mask.to(
                DEVICE
            )
        )

        labels = labels.to(
            DEVICE
        )


        optimizer.zero_grad()


        logits = model(
            input_ids,
            attention_mask
        )


        loss = criterion(
            logits,
            labels
        )


        loss.backward()


        optimizer.step()


        total_train_loss += (
            loss.item()
            * input_ids.size(0)
        )


        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )


    train_loss = (
        total_train_loss
        /
        len(train_loader.dataset)
    )


    (
        val_loss,
        val_macro_f1,
        val_micro_f1,
        _,
        _
    ) = evaluate(
        val_loader,
        threshold=0.5
    )


    print(
        f"\nEpoch {epoch}/{EPOCHS}"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Val Loss:   {val_loss:.4f}"
    )

    print(
        f"Macro-F1:   {val_macro_f1:.4f}"
    )

    print(
        f"Micro-F1:   {val_micro_f1:.4f}"
    )


    history.append(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "macro_f1_05": val_macro_f1,
            "micro_f1_05": val_micro_f1
        }
    )


    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = (
            val_macro_f1
        )

        torch.save(
            model.state_dict(),
            "results/task1/task1_finetuned_3ep_best_model.pt"
        )

        print(
            "Best fine-tuned model saved."
        )


# ==================================================
# LOAD BEST MODEL
# ==================================================

model.load_state_dict(
    torch.load(
        "results/task1/task1_finetuned_3ep_best_model.pt",
        map_location=DEVICE
    )
)


# ==================================================
# GET VALIDATION PROBABILITIES
# ==================================================

(
    _,
    _,
    _,
    val_labels,
    val_probabilities
) = evaluate(
    val_loader,
    threshold=0.5
)


# ==================================================
# TUNE THRESHOLD ON VALIDATION SET
# ==================================================

thresholds = np.arange(
    0.30,
    0.91,
    0.02
)


best_threshold = 0.5

best_threshold_macro_f1 = -1.0

threshold_results = []


print("\n======================================")
print("FINE-TUNED THRESHOLD SEARCH")
print("======================================\n")


for threshold in thresholds:

    predictions = (
        val_probabilities
        >= threshold
    ).astype(int)


    macro = f1_score(
        val_labels,
        predictions,
        average="macro",
        zero_division=0
    )


    micro = f1_score(
        val_labels,
        predictions,
        average="micro",
        zero_division=0
    )


    threshold_results.append(
        {
            "threshold":
                float(threshold),

            "macro_f1":
                float(macro),

            "micro_f1":
                float(micro)
        }
    )


    if macro > (
        best_threshold_macro_f1
    ):

        best_threshold_macro_f1 = (
            macro
        )

        best_threshold = (
            float(threshold)
        )


print(
    f"Best validation threshold: "
    f"{best_threshold:.2f}"
)

print(
    f"Best validation Macro-F1: "
    f"{best_threshold_macro_f1:.4f}"
)


# ==================================================
# FINAL TEST EVALUATION
# ==================================================

(
    test_loss,
    _,
    _,
    test_labels,
    test_probabilities
) = evaluate(
    test_loader,
    threshold=best_threshold
)


test_predictions = (
    test_probabilities
    >= best_threshold
).astype(int)


test_macro_f1 = f1_score(
    test_labels,
    test_predictions,
    average="macro",
    zero_division=0
)


test_micro_f1 = f1_score(
    test_labels,
    test_predictions,
    average="micro",
    zero_division=0
)


print("\n======================================")
print("FINE-TUNED FINAL TEST RESULTS")
print("======================================")

print(
    f"Threshold:     "
    f"{best_threshold:.2f}"
)

print(
    f"Test Loss:     "
    f"{test_loss:.4f}"
)

print(
    f"Test Macro-F1: "
    f"{test_macro_f1:.4f}"
)

print(
    f"Test Micro-F1: "
    f"{test_micro_f1:.4f}"
)


# ==================================================
# SAVE HISTORY
# ==================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    "results/task1/task1_finetuned_3ep_history.csv",
    index=False
)


# ==================================================
# SAVE THRESHOLD SEARCH
# ==================================================

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df.to_csv(
    "results/task1/task1_finetuned_3ep_threshold_search.csv",
    index=False
)


# ==================================================
# SAVE METRICS
# ==================================================

metrics = {

    "model":
        MODEL_NAME,

    "training_mode":
        "last_distilbert_layer_plus_linear_head",

    "epochs":
        EPOCHS,

    "batch_size":
        BATCH_SIZE,

    "max_length":
        MAX_LENGTH,

    "bert_learning_rate":
        BERT_LEARNING_RATE,

    "head_learning_rate":
        HEAD_LEARNING_RATE,

    "best_threshold":
        best_threshold,

    "validation_macro_f1":
        best_threshold_macro_f1,

    "test_loss":
        test_loss,

    "test_macro_f1":
        test_macro_f1,

    "test_micro_f1":
        test_micro_f1
}


with open(
    "results/task1/task1_finetuned_3ep_metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ==================================================
# PLOT FINE-TUNING HISTORY
# ==================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history_df["epoch"],
    history_df["macro_f1_05"],
    marker="o",
    label="Macro-F1"
)

plt.plot(
    history_df["epoch"],
    history_df["micro_f1_05"],
    marker="o",
    label="Micro-F1"
)

plt.xlabel(
    "Fine-tuning Epoch"
)

plt.ylabel(
    "Validation F1"
)

plt.title(
    "Task 1: Lightweight DistilBERT Fine-Tuning"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/task1/task1_finetuned_3ep_f1_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# COMPARE AGAINST FROZEN BASELINE
# ==================================================

try:

    with open(
        "results/task1/task1_tuned_metrics.json",
        "r",
        encoding="utf-8"
    ) as f:

        frozen_metrics = json.load(f)


    comparison = pd.DataFrame(
        [
            {
                "model":
                    "Frozen DistilBERT + Linear",

                "macro_f1":
                    frozen_metrics[
                        "test_macro_f1"
                    ],

                "micro_f1":
                    frozen_metrics[
                        "test_micro_f1"
                    ]
            },

            {
                "model":
                    "Lightly Fine-Tuned DistilBERT",

                "macro_f1":
                    test_macro_f1,

                "micro_f1":
                    test_micro_f1
            }
        ]
    )


    comparison.to_csv(
        "results/task1/task1_model_comparison_3ep.csv",
        index=False
    )


    print(
        "\nModel comparison:"
    )

    print(
        comparison.to_string(
            index=False
        )
    )


except FileNotFoundError:

    print(
        "\nFrozen baseline metrics file "
        "not found. Comparison skipped."
    )


# ==================================================
# FINISHED
# ==================================================

print("\nSaved:")

print(
    "results/task1/task1_finetuned_3ep_best_model.pt"
)

print(
    "results/task1/task1_finetuned_3ep_history.csv"
)

print(
    "results/task1/task1_finetuned_3ep_threshold_search.csv"
)

print(
    "results/task1/task1_finetuned_3ep_metrics.json"
)

print(
    "results/task1/task1_finetuned_3ep_f1_curve.png"
)

print(
    "results/task1/task1_model_comparison_3ep.csv"
)

print(
    "\nTASK 1 FINE-TUNING FINISHED!"
)
