import math

import torch
import torch.nn as nn


# ============================================================
# Dimensions
# ============================================================

BERT_DIM = 768
GNN_DIM = 64
NUM_LABELS = 17

ATTENTION_DIM = 128


# ============================================================
# 1. BERT-only ablation
# ============================================================

class BERTOnlyClassifier(nn.Module):
    """
    Task 3 BERT-only ablation.

    Input:
        t = BERT sequence representation [B, 768]

    Output:
        logits [B, 17]
    """

    def __init__(
        self,
        num_labels=NUM_LABELS,
        dropout=0.30,
    ):
        super().__init__()

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            BERT_DIM,
            num_labels
        )

    def forward(
        self,
        cls_embedding
    ):
        x = self.dropout(
            cls_embedding
        )

        logits = self.classifier(
            x
        )

        return logits


# ============================================================
# 2. GNN-only ablation
# ============================================================

class GNNOnlyClassifier(nn.Module):
    """
    Task 3 GNN-only ablation.

    Input:
        g = graph embedding [B, 64]

    Output:
        logits [B, 17]
    """

    def __init__(
        self,
        num_labels=NUM_LABELS,
        dropout=0.30,
    ):
        super().__init__()

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            GNN_DIM,
            num_labels
        )

    def forward(
        self,
        graph_embedding
    ):
        x = self.dropout(
            graph_embedding
        )

        logits = self.classifier(
            x
        )

        return logits


# ============================================================
# 3. Early concatenation ablation
# ============================================================

class EarlyConcatClassifier(nn.Module):
    """
    Early-fusion ablation.

        z = CONCAT(g, t)

    g : [B, 64]
    t : [B, 768]

    z : [B, 832]
    """

    def __init__(
        self,
        num_labels=NUM_LABELS,
        dropout=0.30,
    ):
        super().__init__()

        self.fusion_dim = (
            GNN_DIM
            + BERT_DIM
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            self.fusion_dim,
            num_labels
        )

    def forward(
        self,
        graph_embedding,
        cls_embedding,
        return_embedding=False,
    ):
        z = torch.cat(
            [
                graph_embedding,
                cls_embedding,
            ],
            dim=-1
        )

        logits = self.classifier(
            self.dropout(z)
        )

        if return_embedding:
            return logits, z

        return logits


# ============================================================
# 4. Cross-attention fusion
# ============================================================

class CrossAttentionFusion(nn.Module):
    """
    Recommended Task 3 fusion.

    Project equation:

        Q = g W_Q
        K = H_text W_K

        A = softmax(
            Q K^T / sqrt(d)
        )

        attended_text = A H_text

        z = CONCAT(
            g,
            attended_text
        )

        y_hat = sigmoid(Wz + b)

    During training this module returns raw logits.
    BCEWithLogitsLoss applies the sigmoid internally
    in a numerically stable way.
    """

    def __init__(
        self,
        num_labels=NUM_LABELS,
        attention_dim=ATTENTION_DIM,
        dropout=0.30,
    ):
        super().__init__()

        self.attention_dim = (
            attention_dim
        )

        # g: 64 -> attention query
        self.query_projection = nn.Linear(
            GNN_DIM,
            attention_dim
        )

        # H_text: 768 -> attention keys
        self.key_projection = nn.Linear(
            BERT_DIM,
            attention_dim
        )

        # Final representation:
        # graph 64 + attended original BERT 768
        self.fusion_dim = (
            GNN_DIM
            + BERT_DIM
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            self.fusion_dim,
            num_labels
        )

    def forward(
        self,
        graph_embedding,
        token_hidden,
        attention_mask=None,
        return_details=False,
    ):
        """
        Args
        ----
        graph_embedding:
            [B, 64]

        token_hidden:
            [B, L, 768]

        attention_mask:
            [B, L]
            1 = real token
            0 = padding token
        """

        # ----------------------------------------------------
        # Query
        # ----------------------------------------------------

        query = self.query_projection(
            graph_embedding
        )

        # [B, 1, d]
        query = query.unsqueeze(1)

        # ----------------------------------------------------
        # Keys
        # ----------------------------------------------------

        keys = self.key_projection(
            token_hidden
        )

        # [B, L, d]

        # ----------------------------------------------------
        # Scaled dot-product attention
        # ----------------------------------------------------

        scores = torch.bmm(
            query,
            keys.transpose(1, 2)
        )

        scores = (
            scores
            / math.sqrt(
                self.attention_dim
            )
        )

        # scores: [B, 1, L]

        # ----------------------------------------------------
        # Ignore padded BERT tokens
        # ----------------------------------------------------

        if attention_mask is not None:

            mask = (
                attention_mask
                .unsqueeze(1)
                .bool()
            )

            scores = scores.masked_fill(
                ~mask,
                torch.finfo(
                    scores.dtype
                ).min
            )

        attention_weights = (
            torch.softmax(
                scores,
                dim=-1
            )
        )

        # ----------------------------------------------------
        # A H_text
        #
        # Important:
        # use ORIGINAL 768-D BERT token embeddings here,
        # matching the project equation.
        # ----------------------------------------------------

        attended_text = torch.bmm(
            attention_weights,
            token_hidden
        )

        attended_text = (
            attended_text.squeeze(1)
        )

        # [B, 768]

        # ----------------------------------------------------
        # z = CONCAT(g, AH_text)
        # ----------------------------------------------------

        z = torch.cat(
            [
                graph_embedding,
                attended_text,
            ],
            dim=-1
        )

        # [B, 832]

        logits = self.classifier(
            self.dropout(z)
        )

        if return_details:

            return {
                "logits": logits,
                "fusion_embedding": z,
                "attention_weights":
                    attention_weights.squeeze(1),
                "attended_text":
                    attended_text,
            }

        return logits
