import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


# --------------------------------
# SETTINGS
# --------------------------------

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 16
DEVICE = torch.device("cpu")


print("Using device:", DEVICE)


# --------------------------------
# LOAD TOKENIZER AND MODEL
# --------------------------------

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading DistilBERT model...")

model = AutoModel.from_pretrained(MODEL_NAME)

model.to(DEVICE)

# We are NOT training BERT at this stage.
model.eval()

print("DistilBERT loaded successfully.")


# --------------------------------
# FUNCTION TO CREATE EMBEDDINGS
# --------------------------------

def create_embeddings(input_file, output_file):

    print("\n--------------------------------")
    print("Processing:", input_file)
    print("--------------------------------")

    df = pd.read_json(
        input_file,
        lines=True
    )

    captions = df["caption"].tolist()
    labels = df["labels"].tolist()

    all_embeddings = []

    # Process captions in small batches
    for start in tqdm(
        range(0, len(captions), BATCH_SIZE),
        desc="Creating embeddings"
    ):

        batch_captions = captions[
            start:start + BATCH_SIZE
        ]

        encoded = tokenizer(
            batch_captions,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)

        # No gradient calculation is needed
        with torch.no_grad():

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # First token representation
            # Shape:
            # batch_size x 768
            cls_embeddings = (
                outputs.last_hidden_state[:, 0, :]
            )

        all_embeddings.append(
            cls_embeddings.cpu()
        )

    # Combine all batches
    all_embeddings = torch.cat(
        all_embeddings,
        dim=0
    )

    label_tensor = torch.tensor(
        labels,
        dtype=torch.float32
    )

    # Save only tensors
    torch.save(
        {
            "embeddings": all_embeddings,
            "labels": label_tensor
        },
        output_file
    )

    print("\nSaved:", output_file)

    print(
        "Embedding shape:",
        all_embeddings.shape
    )

    print(
        "Label shape:",
        label_tensor.shape
    )


# --------------------------------
# PROCESS TRAIN / VAL / TEST
# --------------------------------

create_embeddings(
    "data/task1/musiccaps_train.jsonl",
    "data/task1/train_embeddings.pt"
)

create_embeddings(
    "data/task1/musiccaps_val.jsonl",
    "data/task1/val_embeddings.pt"
)

create_embeddings(
    "data/task1/musiccaps_test.jsonl",
    "data/task1/test_embeddings.pt"
)


print("\n================================")
print("ALL EMBEDDINGS CREATED!")
print("================================")
