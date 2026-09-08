from pathlib import Path

import torch
import torch.nn as nn

from transformers import (
    DistilBertConfig,
    DistilBertModel,
    DistilBertTokenizerFast,
)


BERT_HIDDEN_DIM = 768
DEFAULT_MODEL_NAME = "distilbert-base-uncased"


class Task3BERTEncoder(nn.Module):
    """
    Task 3 semantic encoder.

    Loads the fine-tuned DistilBERT encoder learned in Task 1,
    while discarding the old Task 1 30-label classifier head.

    Returns:
        token_hidden: [batch, sequence_length, 768]
        cls_embedding: [batch, 768]
    """

    def __init__(
        self,
        checkpoint_path,
        freeze=True,
    ):
        super().__init__()

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Task 1 checkpoint not found: "
                f"{checkpoint_path}"
            )

        # ----------------------------------------------------
        # Build exact DistilBERT architecture.
        #
        # Defaults correspond to distilbert-base-uncased:
        # 6 layers, hidden size 768, 12 heads,
        # FFN hidden size 3072.
        # ----------------------------------------------------

        config = DistilBertConfig()

        self.bert = DistilBertModel(
            config
        )

        # ----------------------------------------------------
        # Load Task 1 state dictionary.
        # ----------------------------------------------------

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        if not isinstance(checkpoint, dict):
            raise TypeError(
                "Expected Task 1 checkpoint "
                "to contain a state dictionary."
            )

        # Task 1 state keys:
        #
        # bert.embeddings....
        # bert.transformer....
        # classifier.weight
        # classifier.bias
        #
        # Remove the "bert." prefix and ignore old
        # 30-label classifier parameters.

        bert_state = {
            key[len("bert."):]: value
            for key, value in checkpoint.items()
            if key.startswith("bert.")
        }

        missing, unexpected = (
            self.bert.load_state_dict(
                bert_state,
                strict=False
            )
        )

        if missing:
            raise RuntimeError(
                f"Missing BERT parameters: {missing}"
            )

        if unexpected:
            raise RuntimeError(
                f"Unexpected BERT parameters: "
                f"{unexpected}"
            )

        if freeze:
            self.freeze_all()

    def freeze_all(self):
        """
        Freeze the full DistilBERT encoder.
        """

        for parameter in self.bert.parameters():
            parameter.requires_grad = False

    def unfreeze_last_n_layers(
        self,
        n_layers=1
    ):
        """
        Partial BERT fine-tuning for final Task 3 training.

        Example:
            n_layers=1
        unfreezes only transformer layer 5.
        """

        self.freeze_all()

        if n_layers <= 0:
            return

        layers = (
            self.bert.transformer.layer
        )

        n_layers = min(
            n_layers,
            len(layers)
        )

        for layer in layers[-n_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

    def forward(
        self,
        input_ids,
        attention_mask,
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        token_hidden = (
            outputs.last_hidden_state
        )

        # DistilBERT uses the first token representation
        # as the sequence-level representation.
        cls_embedding = (
            token_hidden[:, 0, :]
        )

        return (
            token_hidden,
            cls_embedding
        )


def load_task3_tokenizer(
    model_name=DEFAULT_MODEL_NAME
):
    """
    DistilBERT tokenizer used by Task 1 and Task 3.
    """

    return (
        DistilBertTokenizerFast
        .from_pretrained(
            model_name
        )
    )
