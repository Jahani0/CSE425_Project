import math

import torch
import torch.nn as nn


# ============================================================
# Dimensions
# ============================================================

BERT_DIM = 768
GNN_DIM = 64
NUM_LABELS = 17

ATTENTION_DIM = 256
FUSION_HIDDEN_DIM = 256


# ============================================================
# 1. BERT-only ablation
# ============================================================

class BERTOnlyClassifier(nn.Module):

    def __init__(
        self,
        num_labels=NUM_LABELS,
        dropout=0.30,
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            BERT_DIM,
            num_labels
        )

    def forward(
        self,
        cls_embedding
    ):
        return self.classifier(
            self.dropout(
                cls_embedding
            )
        )


# ============================================================
# 2. GNN-only ablation
# ============================================================

class GNNOnlyClassifier(nn.Module):

    def __init__(
        self,
        num_labels=NUM_LABELS,
        dropout=0.30,
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            GNN_DIM,
            num_labels
        )

    def forward(
        self,
        graph_embedding
    ):
        return self.classifier(
            self.dropout(
                graph_embedding
            )
        )


# ============================================================
# 3. Early concatenation ablation
# ============================================================

class EarlyConcatClassifier(nn.Module):

    def __init__(
        self,
        num_labels=NUM_LABELS,
        dropout=0.30,
    ):
        super().__init__()

        self.fusion_dim = (
            GNN_DIM + BERT_DIM
        )

        self.dropout = nn.Dropout(dropout)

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
                cls_embedding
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
# 4. Final Cross-Attention GNN-BERT Fusion
# ============================================================

class CrossAttentionFusion(nn.Module):
    """
    Final Task 3 cross-attention architecture.

        Q = g W_Q
        K = H_text W_K

        A = softmax(QK^T / sqrt(d))

        attended_text = A H_text

        z = CONCAT(g, attended_text)

        z
        -> LayerNorm
        -> Linear(832, 256)
        -> GELU
        -> Dropout
        -> Linear(256, num_labels)
    """

    def __init__(
        self,
        num_labels=NUM_LABELS,
        attention_dim=ATTENTION_DIM,
        hidden_dim=FUSION_HIDDEN_DIM,
        dropout=0.20,
    ):
        super().__init__()

        self.attention_dim = attention_dim

        # Graph embedding -> query
        self.query_projection = nn.Linear(
            GNN_DIM,
            attention_dim
        )

        # BERT token representations -> keys
        self.key_projection = nn.Linear(
            BERT_DIM,
            attention_dim
        )

        # g (64) + attended BERT (768)
        self.fusion_dim = (
            GNN_DIM + BERT_DIM
        )

        self.norm = nn.LayerNorm(
            self.fusion_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                self.fusion_dim,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                num_labels
            )
        )

    def forward(
        self,
        graph_embedding,
        token_hidden,
        attention_mask=None,
        return_details=False,
    ):

        # ----------------------------------------------------
        # Q = g W_Q
        # ----------------------------------------------------

        query = self.query_projection(
            graph_embedding
        ).unsqueeze(1)

        # [B, 1, attention_dim]

        # ----------------------------------------------------
        # K = H_text W_K
        # ----------------------------------------------------

        keys = self.key_projection(
            token_hidden
        )

        # [B, L, attention_dim]

        # ----------------------------------------------------
        # A = softmax(QK^T / sqrt(d))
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

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # ----------------------------------------------------
        # attended_text = A H_text
        # ----------------------------------------------------

        attended_text = torch.bmm(
            attention_weights,
            token_hidden
        ).squeeze(1)

        # ----------------------------------------------------
        # z = CONCAT(g, attended_text)
        # ----------------------------------------------------

        z = torch.cat(
            [
                graph_embedding,
                attended_text
            ],
            dim=-1
        )

        normalized_z = self.norm(z)

        logits = self.classifier(
            normalized_z
        )

        if return_details:

            return {
                "logits":
                    logits,

                "fusion_embedding":
                    z,

                "attention_weights":
                    attention_weights.squeeze(1),

                "attended_text":
                    attended_text,
            }

        return logits
