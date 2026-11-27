
# ============================================================
# MSTP V3 NR-AR — MODEL ARCHITECTURES
# File: reproduction/models.py
# ============================================================

import torch
import torch.nn as nn

from torch_geometric.nn import (
    SAGEConv,
    GINEConv,
    GATConv,
    global_mean_pool
)


# ============================================================
# 1. GRAPH SAGE
# ============================================================

class V3GraphSAGE(nn.Module):

    """
    GraphSAGE architecture.

    Node features: 10
    Hidden channels: 64
    Convolution layers: 2

    Note:
    This architecture does not consume edge_attr.
    """

    def __init__(
        self,
        node_features=10,
        hidden=64
    ):

        super().__init__()

        self.conv1 = SAGEConv(
            node_features,
            hidden
        )

        self.conv2 = SAGEConv(
            hidden,
            hidden
        )

        self.classifier = nn.Linear(
            hidden,
            1
        )

    def forward(
        self,
        x,
        edge_index,
        batch
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = torch.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        x = torch.relu(x)

        x = global_mean_pool(
            x,
            batch
        )

        output = self.classifier(x)

        return output.view(-1)


# ============================================================
# 2. GINE
# ============================================================

class V3GINE(nn.Module):

    """
    Edge-aware GINE architecture.

    Node features: 10
    Edge features: 9
    Hidden channels: 64
    Convolution layers: 2
    """

    def __init__(
        self,
        node_features=10,
        hidden=64,
        edge_dim=9
    ):

        super().__init__()

        # First GINE neural network.
        nn1 = nn.Sequential(
            nn.Linear(
                node_features,
                hidden
            ),
            nn.ReLU(),
            nn.Linear(
                hidden,
                hidden
            )
        )

        self.conv1 = GINEConv(
            nn1,
            edge_dim=edge_dim,
            train_eps=True
        )

        # Second GINE neural network.
        nn2 = nn.Sequential(
            nn.Linear(
                hidden,
                hidden
            ),
            nn.ReLU(),
            nn.Linear(
                hidden,
                hidden
            )
        )

        self.conv2 = GINEConv(
            nn2,
            edge_dim=edge_dim,
            train_eps=True
        )

        self.classifier = nn.Linear(
            hidden,
            1
        )

    def forward(
        self,
        x,
        edge_index,
        batch,
        edge_attr
    ):

        x = self.conv1(
            x,
            edge_index,
            edge_attr
        )

        x = torch.relu(x)

        x = self.conv2(
            x,
            edge_index,
            edge_attr
        )

        x = torch.relu(x)

        x = global_mean_pool(
            x,
            batch
        )

        output = self.classifier(x)

        return output.view(-1)


# ============================================================
# 3. GRAPH ATTENTION NETWORK
# ============================================================

class V3GAT(nn.Module):

    """
    Graph Attention Network.

    Node features: 10
    First layer: 64 channels, 4 attention heads
    Second layer: 64 channels, 1 attention head

    Note:
    This architecture does not consume edge_attr.
    """

    def __init__(
        self,
        node_features=10,
        hidden=64
    ):

        super().__init__()

        self.conv1 = GATConv(
            node_features,
            hidden,
            heads=4,
            concat=True
        )

        self.conv2 = GATConv(
            hidden * 4,
            hidden,
            heads=1,
            concat=True
        )

        self.classifier = nn.Linear(
            hidden,
            1
        )

    def forward(
        self,
        x,
        edge_index,
        batch
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = torch.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        x = torch.relu(x)

        x = global_mean_pool(
            x,
            batch
        )

        output = self.classifier(x)

        return output.view(-1)


# ============================================================
# 4. ARCHITECTURE SUMMARY
# ============================================================

def print_model_summary():

    print("\nMSTP V3 NR-AR MODEL ARCHITECTURES")
    print("=" * 60)

    models = {
        "GraphSAGE": V3GraphSAGE(),
        "GINE": V3GINE(),
        "GAT": V3GAT()
    }

    for name, model in models.items():

        parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        print(f"\n{name}")
        print("-" * 40)
        print(model)
        print(f"Trainable parameters: {parameters:,}")


if __name__ == "__main__":

    print_model_summary()

    print("\n[PASS] Model classes initialized successfully.")
