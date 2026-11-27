
# ============================================================
# MSTP V3 NR-AR — DATASET VERIFICATION
# File: reproduction/dataset_check.py
# ============================================================

import urllib.request
from pathlib import Path
import hashlib
import torch

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

DATASET_URL = (
    "https://github.com/siddharth70286-design/"
    "MSTP-Molecular-Structure-And-Toxicity-Predictor-/"
    "releases/download/v3.0-dataset/"
    "v3_nr_ar_graph_dataset.pt"
)

# Dataset will be stored in the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "v3_nr_ar_graph_dataset.pt"

EXPECTED_GRAPHS = 7258
EXPECTED_POSITIVES = 308
EXPECTED_NEGATIVES = 6950
EXPECTED_NODE_FEATURES = 10
EXPECTED_EDGE_FEATURES = 9


# ------------------------------------------------------------
# 2. DOWNLOAD DATASET IF REQUIRED
# ------------------------------------------------------------

def download_dataset():

    if DATASET_PATH.exists():
        print("[INFO] Dataset already exists.")
        return

    print("[INFO] Dataset not found locally.")
    print("[INFO] Downloading from GitHub Release...")

    try:
        urllib.request.urlretrieve(
            DATASET_URL,
            DATASET_PATH
        )

        print("[PASS] Dataset downloaded successfully.")

    except Exception as error:
        raise RuntimeError(
            f"Dataset download failed: {error}"
        )


# ------------------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------------------

def load_dataset():

    print("\n[INFO] Loading graph dataset...")

    try:
        try:
            graphs = torch.load(
                DATASET_PATH,
                map_location="cpu",
                weights_only=False
            )
        except TypeError:
            # Compatibility with older PyTorch versions.
            graphs = torch.load(
                DATASET_PATH,
                map_location="cpu"
            )

    except Exception as error:
        raise RuntimeError(
            f"Dataset loading failed: {error}"
        )

    if not isinstance(graphs, (list, tuple)):
        raise TypeError(
            "Expected dataset to contain a list or tuple of graphs."
        )

    print("[PASS] Dataset loaded successfully.")

    return graphs


# ------------------------------------------------------------
# 4. DATASET-LEVEL VERIFICATION
# ------------------------------------------------------------

def verify_dataset(graphs):

    print("\n" + "=" * 65)
    print("MSTP V3 NR-AR DATASET AUDIT")
    print("=" * 65)

    total_graphs = len(graphs)

    labels = []

    for graph in graphs:

        if graph.y is None:
            raise ValueError("A graph has a missing label.")

        if graph.y.numel() != 1:
            raise ValueError(
                "Expected exactly one label per graph."
            )

        labels.append(int(graph.y.item()))

    positive = sum(labels)
    negative = total_graphs - positive

    print(f"Total graphs       : {total_graphs}")
    print(f"Positive samples   : {positive}")
    print(f"Negative samples   : {negative}")
    print(
        f"Positive percentage: "
        f"{positive / total_graphs * 100:.2f}%"
    )

    assert total_graphs == EXPECTED_GRAPHS, (
        "Unexpected graph count."
    )

    assert positive == EXPECTED_POSITIVES, (
        "Unexpected positive count."
    )

    assert negative == EXPECTED_NEGATIVES, (
        "Unexpected negative count."
    )

    print("[PASS] Dataset size and class distribution verified.")


# ------------------------------------------------------------
# 5. GRAPH FEATURE VERIFICATION
# ------------------------------------------------------------

def verify_graph_features(graphs):

    print("\n" + "-" * 65)
    print("GRAPH FEATURE AUDIT")
    print("-" * 65)

    for index, graph in enumerate(graphs):

        required_fields = [
            "x",
            "edge_index",
            "edge_attr",
            "y"
        ]

        for field in required_fields:
            if not hasattr(graph, field):
                raise ValueError(
                    f"Graph {index} is missing {field}."
                )

        x = graph.x
        edge_index = graph.edge_index
        edge_attr = graph.edge_attr

        if x is None or edge_index is None or edge_attr is None:
            raise ValueError(
                f"Graph {index} contains a missing tensor."
            )

        if x.ndim != 2:
            raise ValueError(
                f"Graph {index}: invalid node feature dimensions."
            )

        if x.shape[1] != EXPECTED_NODE_FEATURES:
            raise ValueError(
                f"Graph {index}: expected 10 node features, "
                f"found {x.shape[1]}."
            )

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                f"Graph {index}: invalid edge_index shape."
            )

        if edge_attr.ndim != 2:
            raise ValueError(
                f"Graph {index}: invalid edge_attr dimensions."
            )

        if edge_attr.shape[1] != EXPECTED_EDGE_FEATURES:
            raise ValueError(
                f"Graph {index}: expected 9 edge features, "
                f"found {edge_attr.shape[1]}."
            )

        if edge_index.shape[1] != edge_attr.shape[0]:
            raise ValueError(
                f"Graph {index}: edge_index and edge_attr "
                "do not have matching edge counts."
            )

        if edge_index.numel() > 0:
            if edge_index.min() < 0:
                raise ValueError(
                    f"Graph {index}: negative node index found."
                )

            if edge_index.max() >= x.shape[0]:
                raise ValueError(
                    f"Graph {index}: edge references "
                    "a nonexistent node."
                )

        if not torch.isfinite(x).all():
            raise ValueError(
                f"Graph {index}: non-finite node features."
            )

        if not torch.isfinite(edge_attr).all():
            raise ValueError(
                f"Graph {index}: non-finite edge features."
            )

    first_graph = graphs[0]

    print(f"Node feature shape : {list(first_graph.x.shape)}")
    print(f"Edge index shape   : {list(first_graph.edge_index.shape)}")
    print(f"Edge feature shape : {list(first_graph.edge_attr.shape)}")

    print("[PASS] All graph structures and feature dimensions verified.")


# ------------------------------------------------------------
# 6. SHA256 CHECKSUM
# ------------------------------------------------------------

def calculate_sha256():

    print("\n[INFO] Calculating dataset SHA256...")

    sha256 = hashlib.sha256()

    with open(DATASET_PATH, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    checksum = sha256.hexdigest()

    print(f"SHA256: {checksum}")

    return checksum


# ------------------------------------------------------------
# 7. MAIN EXECUTION
# ------------------------------------------------------------

def main():

    print("\nMSTP V3 NR-AR REPRODUCTION")
    print("Dataset verification started.")

    download_dataset()

    graphs = load_dataset()

    verify_dataset(graphs)

    verify_graph_features(graphs)

    calculate_sha256()

    print("\n" + "=" * 65)
    print("FINAL RESULT: ALL DATASET CHECKS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
