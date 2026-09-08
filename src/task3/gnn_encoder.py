from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import (
    SAGEConv,
    global_mean_pool,
)


NODE_FEATURE_DIM = 32
GNN_HIDDEN_DIM = 64
GNN_OUTPUT_DIM = 64


class Task3GraphSAGEEncoder(nn.Module):
    """
    Task 3 structural encoder.

    Reuses the two GraphSAGE layers trained in Task 2
    and removes the old 10-class GTZAN classifier.

    Input:
        node features = 32-D MFCC/chroma features

    Output:
        graph embedding g = 64-D
    """

    def __init__(
        self,
        checkpoint_path,
        dropout=0.30,
        freeze=False,
    ):
        super().__init__()

        self.conv1 = SAGEConv(
            NODE_FEATURE_DIM,
            GNN_HIDDEN_DIM
        )

        self.conv2 = SAGEConv(
            GNN_HIDDEN_DIM,
            GNN_OUTPUT_DIM
        )

        self.dropout = dropout

        self.load_task2_weights(
            checkpoint_path
        )

        if freeze:
            self.freeze_all()

    def load_task2_weights(
        self,
        checkpoint_path
    ):
        checkpoint_path = Path(
            checkpoint_path
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Task 2 checkpoint not found: "
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        if not isinstance(checkpoint, dict):
            raise TypeError(
                "Expected Task 2 checkpoint "
                "to contain a state dictionary."
            )

        # Keep only GraphSAGE layers.
        # Ignore old classifier.weight / classifier.bias.

        encoder_state = {
            key: value
            for key, value in checkpoint.items()
            if (
                key.startswith("conv1.")
                or key.startswith("conv2.")
            )
        }

        current_state = (
            self.state_dict()
        )

        expected_encoder_keys = {
            key
            for key in current_state
            if (
                key.startswith("conv1.")
                or key.startswith("conv2.")
            )
        }

        if set(encoder_state) != expected_encoder_keys:

            missing = (
                expected_encoder_keys
                - set(encoder_state)
            )

            unexpected = (
                set(encoder_state)
                - expected_encoder_keys
            )

            raise RuntimeError(
                "Task 2 GraphSAGE architecture mismatch.\n"
                f"Missing: {sorted(missing)}\n"
                f"Unexpected: {sorted(unexpected)}"
            )

        current_state.update(
            encoder_state
        )

        self.load_state_dict(
            current_state
        )

    def freeze_all(self):
        for parameter in self.parameters():
            parameter.requires_grad = False

    def unfreeze_all(self):
        for parameter in self.parameters():
            parameter.requires_grad = True

    def forward(
        self,
        x,
        edge_index,
        batch,
    ):
        # Task 2 architecture:
        # SAGEConv(32,64)
        # ReLU
        # Dropout(0.30)
        # SAGEConv(64,64)
        # ReLU
        # Global mean pooling

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(
            x,
            edge_index
        )

        x = F.relu(x)

        graph_embedding = (
            global_mean_pool(
                x,
                batch
            )
        )

        return graph_embedding
