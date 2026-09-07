import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import (
    SAGEConv,
    global_mean_pool
)


# ============================================================
# GRAPHSAGE MODEL
# ============================================================

class GraphSAGEGenreClassifier(nn.Module):

    def __init__(
        self,
        input_dim=32,
        hidden_dim=64,
        num_classes=10,
        dropout=0.30
    ):

        super().__init__()

        self.conv1 = SAGEConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = SAGEConv(
            hidden_dim,
            hidden_dim
        )

        self.dropout = dropout

        self.classifier = nn.Linear(
            hidden_dim,
            num_classes
        )


    def forward(
        self,
        x,
        edge_index,
        batch
    ):

        # GraphSAGE layer 1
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


        # GraphSAGE layer 2
        x = self.conv2(
            x,
            edge_index
        )

        x = F.relu(x)


        # Graph-level representation
        x = global_mean_pool(
            x,
            batch
        )


        # Genre logits
        logits = self.classifier(x)

        return logits