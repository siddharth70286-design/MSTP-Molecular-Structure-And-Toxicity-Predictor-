
# ============================================================
# MSTP V3 NR-AR — ARCHITECTURE SMOKE TEST
# File: reproduction/smoke_test.py
# ============================================================

import torch

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from models import V3GraphSAGE, V3GINE, V3GAT
from training import model_forward


def main():

    print("=" * 60)
    print("MSTP V3 NR-AR — ARCHITECTURE SMOKE TEST")
    print("=" * 60)

    # Create small synthetic molecular graphs.
    graphs = []

    for _ in range(8):

        num_nodes = 12
        num_edges = 24

        x = torch.randn(num_nodes, 10)

        edge_index = torch.randint(
            0,
            num_nodes,
            (2, num_edges)
        )

        edge_attr = torch.randn(num_edges, 9)

        y = torch.randint(
            0,
            2,
            (1,)
        ).float()

        graphs.append(
            Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y
            )
        )

    loader = DataLoader(
        graphs,
        batch_size=4,
        shuffle=False
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    models = {
        "GraphSAGE": V3GraphSAGE(),
        "GINE": V3GINE(),
        "GAT": V3GAT()
    }

    for model_name, model in models.items():

        print(f"\nTesting {model_name}...")

        model = model.to(device)

        batch = next(iter(loader)).to(device)

        # Forward pass.
        logits = model_forward(
            model,
            batch,
            model_name
        )

        # Expected output: one logit per graph.
        assert logits.shape == (4,), (
            f"{model_name}: unexpected output shape "
            f"{logits.shape}"
        )

        # Verify finite outputs.
        assert torch.isfinite(logits).all(), (
            f"{model_name}: non-finite output detected."
        )

        # Backpropagation test.
        loss = logits.sum()

        loss.backward()

        gradients_exist = any(
            parameter.grad is not None
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        assert gradients_exist, (
            f"{model_name}: gradients were not generated."
        )

        print("Output shape:", tuple(logits.shape))
        print("Forward pass: PASS")
        print("Backward pass: PASS")

    print("\n" + "=" * 60)
    print("ALL THREE ARCHITECTURE TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
