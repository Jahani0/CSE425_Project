import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path("/kaggle/working/CSE425_Project")

sys.path.insert(
    0,
    str(REPO_DIR / "src/task3")
)

from bert_encoder import (
    Task3BERTEncoder,
    load_task3_tokenizer,
)

from gnn_encoder import (
    Task3GraphSAGEEncoder,
)


DATASET_PATH = (
    REPO_DIR
    / "data/task3/task3_dataset.csv"
)

GRAPH_CACHE_PATH = (
    REPO_DIR
    / "data/task3/processed/task3_graph_cache.npz"
)

TASK1_CHECKPOINT = Path(
    "/kaggle/input/datasets/raiseenjahan/"
    "task1-distilbert-3-epoch-checkpoint/"
    "task1_finetuned_3ep_best_model.pt"
)

TASK2_CHECKPOINT = (
    REPO_DIR
    / "results/task2/graphsage/models/"
    "graphsage_best.pt"
)

OUTPUT_PATH = (
    REPO_DIR
    / "data/task3/processed/"
    "task3_encoder_cache.npz"
)

META_PATH = (
    REPO_DIR
    / "data/task3/task3_encoder_cache_meta.json"
)


# ============================================================
# Configuration
# ============================================================

MAX_LENGTH = 32

BERT_BATCH_SIZE = 256
GNN_BATCH_SIZE = 1024

NUM_NODES = 6
BERT_DIM = 768
GNN_DIM = 64


# ============================================================
# Main
# ============================================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # Load paired Task 3 data
    # --------------------------------------------------------

    dataset = pd.read_csv(
        DATASET_PATH,
        dtype={"clip_id": str}
    )

    graph_cache = np.load(
        GRAPH_CACHE_PATH
    )

    x_all = graph_cache["x"]
    adjacency_all = graph_cache[
        "adjacency"
    ]

    total = len(dataset)

    if len(x_all) != total:
        raise ValueError(
            "Dataset and graph cache "
            "length mismatch."
        )

    print("Samples:", total)

    # ========================================================
    # Tokenization
    # ========================================================

    print("\nLoading tokenizer...")

    tokenizer = (
        load_task3_tokenizer()
    )

    print(
        "Tokenizing all Task 3 text..."
    )

    tokenized = tokenizer(
        dataset["text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="np"
    )

    input_ids = (
        tokenized["input_ids"]
        .astype(np.int32)
    )

    attention_mask = (
        tokenized["attention_mask"]
        .astype(np.uint8)
    )

    print(
        "input_ids:",
        input_ids.shape
    )

    print(
        "attention_mask:",
        attention_mask.shape
    )

    # ========================================================
    # Frozen pretrained BERT CLS cache
    # ========================================================

    print(
        "\nLoading Task 1 "
        "DistilBERT encoder..."
    )

    bert = Task3BERTEncoder(
        TASK1_CHECKPOINT,
        freeze=True
    ).to(device)

    bert.eval()

    bert_cls = np.empty(
        (
            total,
            BERT_DIM
        ),
        dtype=np.float16
    )

    print(
        "Caching BERT CLS embeddings..."
    )

    for start in range(
        0,
        total,
        BERT_BATCH_SIZE
    ):

        end = min(
            start + BERT_BATCH_SIZE,
            total
        )

        ids = torch.from_numpy(
            input_ids[start:end]
        ).long().to(device)

        mask = torch.from_numpy(
            attention_mask[start:end]
        ).long().to(device)

        with torch.no_grad():

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(
                    device.type == "cuda"
                )
            ):

                _, cls_embedding = bert(
                    ids,
                    mask
                )

        bert_cls[start:end] = (
            cls_embedding
            .float()
            .cpu()
            .numpy()
            .astype(np.float16)
        )

        if (
            end % 2048 == 0
            or end == total
        ):
            print(
                f"BERT: {end}/{total}"
            )

    del bert

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ========================================================
    # Frozen pretrained GraphSAGE cache
    # ========================================================

    print(
        "\nLoading Task 2 "
        "GraphSAGE encoder..."
    )

    gnn = Task3GraphSAGEEncoder(
        TASK2_CHECKPOINT,
        freeze=True
    ).to(device)

    gnn.eval()

    gnn_embeddings = np.empty(
        (
            total,
            GNN_DIM
        ),
        dtype=np.float16
    )

    print(
        "Caching GraphSAGE embeddings..."
    )

    for start in range(
        0,
        total,
        GNN_BATCH_SIZE
    ):

        end = min(
            start + GNN_BATCH_SIZE,
            total
        )

        batch_x_np = (
            x_all[start:end]
        )

        batch_adj_np = (
            adjacency_all[start:end]
        )

        batch_size = (
            end - start
        )

        # ----------------------------------------------------
        # Flatten nodes from:
        #
        # [B, 6, 32]
        # ->
        # [B*6, 32]
        # ----------------------------------------------------

        x = torch.from_numpy(
            batch_x_np.reshape(
                -1,
                batch_x_np.shape[-1]
            )
        ).float().to(device)

        # ----------------------------------------------------
        # Convert dense adjacency batch to one PyG
        # disconnected mini-batch edge_index.
        # ----------------------------------------------------

        graph_id, source, target = (
            np.nonzero(
                batch_adj_np
            )
        )

        global_source = (
            graph_id * NUM_NODES
            + source
        )

        global_target = (
            graph_id * NUM_NODES
            + target
        )

        edge_index = torch.from_numpy(
            np.stack(
                [
                    global_source,
                    global_target,
                ],
                axis=0
            )
        ).long().to(device)

        batch_vector = (
            torch.arange(
                batch_size,
                device=device
            )
            .repeat_interleave(
                NUM_NODES
            )
        )

        with torch.no_grad():

            graph_embedding = gnn(
                x,
                edge_index,
                batch_vector
            )

        gnn_embeddings[
            start:end
        ] = (
            graph_embedding
            .float()
            .cpu()
            .numpy()
            .astype(np.float16)
        )

        if (
            end % 4096 == 0
            or end == total
        ):
            print(
                f"GNN: {end}/{total}"
            )

    # ========================================================
    # Validation
    # ========================================================

    if not np.isfinite(
        bert_cls
    ).all():
        raise RuntimeError(
            "BERT cache contains "
            "non-finite values."
        )

    if not np.isfinite(
        gnn_embeddings
    ).all():
        raise RuntimeError(
            "GNN cache contains "
            "non-finite values."
        )

    # ========================================================
    # Save compact cache
    # ========================================================

    print("\nSaving encoder cache...")

    np.savez_compressed(
        OUTPUT_PATH,
        input_ids=input_ids,
        attention_mask=attention_mask,
        bert_cls=bert_cls,
        gnn_embedding=gnn_embeddings,
    )

    cache_size_mb = (
        OUTPUT_PATH.stat().st_size
        / (1024 ** 2)
    )

    metadata = {
        "num_samples": int(total),
        "max_length": MAX_LENGTH,
        "bert_dimension": BERT_DIM,
        "gnn_dimension": GNN_DIM,
        "input_ids_shape":
            list(input_ids.shape),
        "attention_mask_shape":
            list(attention_mask.shape),
        "bert_cls_shape":
            list(bert_cls.shape),
        "gnn_embedding_shape":
            list(gnn_embeddings.shape),
        "bert_cache_dtype":
            str(bert_cls.dtype),
        "gnn_cache_dtype":
            str(gnn_embeddings.dtype),
        "task1_checkpoint":
            TASK1_CHECKPOINT.name,
        "task2_checkpoint":
            TASK2_CHECKPOINT.name,
    }

    with open(
        META_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    print("\nENCODER CACHE COMPLETE")
    print("======================")

    print(
        "input_ids:",
        input_ids.shape
    )

    print(
        "BERT CLS:",
        bert_cls.shape
    )

    print(
        "GNN embeddings:",
        gnn_embeddings.shape
    )

    print(
        "Cache size:",
        round(cache_size_mb, 2),
        "MB"
    )

    print(
        "Saved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
