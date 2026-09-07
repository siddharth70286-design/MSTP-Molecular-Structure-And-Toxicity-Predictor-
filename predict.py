# ============================================================
# MOLECULAR PROPERTY PREDICTOR
# BACKWARD-COMPATIBLE + V3 PRODUCTION PIPELINE
# ============================================================

import os
import glob
import json
import warnings

import torch
import joblib

from rdkit import Chem
from torch_geometric.data import Data

from gnn_models import (
    GCN,
    GIN,
    GraphSAGE,
    GAT,
    CategoricalBondAwareGIN,
    V3GAT,
    V3GraphSAGE,
)

warnings.filterwarnings("ignore")


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")


# ============================================================
# V3 PATHS
# ============================================================

V3_MODEL_PATH = "v3_model.pt"
V3_GAT_MODEL_PATH = "v3_gat_model.pt"
V3_GRAPHSAGE_MODEL_PATH = "v3_graphsage_model.pt"

V3_CONFIG_PATH = "v3_config.json"

V3_RF_PATH = "tox_model_200trees.pkl"


# ============================================================
# V3 DEFAULT CONFIGURATION
# ============================================================

V3_NODE_FEATURE_DIM = 10
V3_EDGE_FEATURE_DIM = 9
V3_HIDDEN_DIM = 64
V3_NUM_GINE_LAYERS = 2
V3_THRESHOLD = 0.94


# ============================================================
# LOAD V3 CONFIGURATION
# ============================================================

def load_v3_config():

    config_path = V3_CONFIG_PATH

    if not os.path.isfile(config_path):
        return {
            "node_feature_dim": V3_NODE_FEATURE_DIM,
            "edge_feature_dim": V3_EDGE_FEATURE_DIM,
            "hidden_dim": V3_HIDDEN_DIM,
            "num_gine_layers": V3_NUM_GINE_LAYERS,
            "decision_threshold": V3_THRESHOLD,
        }

    try:

        with open(config_path, "r") as f:
            config = json.load(f)

        # Validate critical configuration.
        assert config["node_feature_dim"] == 10
        assert config["edge_feature_dim"] == 9
        assert config["hidden_dim"] == 64
        assert config["num_gine_layers"] == 2
        assert config["decision_threshold"] == 0.94

        return config

    except Exception as e:

        raise RuntimeError(
            f"Invalid V3 configuration: {e}"
        )


V3_CONFIG = load_v3_config()

V3_NODE_FEATURE_DIM = V3_CONFIG["node_feature_dim"]
V3_EDGE_FEATURE_DIM = V3_CONFIG["edge_feature_dim"]
V3_HIDDEN_DIM = V3_CONFIG["hidden_dim"]
V3_NUM_GINE_LAYERS = V3_CONFIG["num_gine_layers"]
V3_THRESHOLD = V3_CONFIG["decision_threshold"]


# ============================================================
# EXISTING MODEL DICTIONARY
# ============================================================

MODEL_MAP = {
    "GCN": GCN,
    "GIN": GIN,
    "GraphSAGE": GraphSAGE,
    "GAT": GAT,
}


# ============================================================
# MODEL FILE SEARCH
# ============================================================

def find_model_file(model_name, dataset, property_name):

    pattern = f"{model_name}_{dataset}_*.pth"

    files = glob.glob(pattern)

    if len(files) == 1:
        return files[0]

    property_lower = property_name.lower()

    for file in files:

        if property_lower in file.lower():
            return file

    raise FileNotFoundError(
        f"No model found for "
        f"{model_name} {dataset} {property_name}"
    )


# ============================================================
# LOAD EXISTING MODEL
# ============================================================

def load_model(
    model_name,
    dataset,
    property_name
):

    if model_name not in MODEL_MAP:

        raise ValueError(
            f"Unknown existing model: {model_name}"
        )

    model_file = find_model_file(
        model_name,
        dataset,
        property_name
    )

    model = MODEL_MAP[model_name]()

    state_dict = torch.load(
        model_file,
        map_location=DEVICE
    )

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# LEGACY SMILES → GRAPH
# ============================================================
#
# IMPORTANT:
# This representation MUST NOT be changed.
#
# The existing 37 model artifacts use:
#
# 5 node features
# 0 edge features
#
# ============================================================

def mol_to_graph(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    x = []

    for atom in mol.GetAtoms():

        x.append([
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetHybridization().real,
            int(atom.GetIsAromatic()),
        ])

    x = torch.tensor(
        x,
        dtype=torch.float
    )

    edge_index = []

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        edge_index.append([i, j])
        edge_index.append([j, i])

    if len(edge_index) == 0:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    else:

        edge_index = torch.tensor(
            edge_index,
            dtype=torch.long
        ).t().contiguous()

    graph = Data(
        x=x,
        edge_index=edge_index
    )

    graph.batch = torch.zeros(
        graph.num_nodes,
        dtype=torch.long
    )

    return graph


# ============================================================
# LEGACY CLASSIFICATION
# ============================================================

def predict_classification(
    smiles,
    model_name,
    dataset,
    property_name
):

    graph = mol_to_graph(smiles)

    if graph is None:
        raise ValueError(
            "Invalid SMILES"
        )

    graph = graph.to(DEVICE)

    model = load_model(
        model_name,
        dataset,
        property_name
    )

    with torch.no_grad():

        output = model(
            graph.x,
            graph.edge_index,
            graph.batch
        )

        probability = torch.sigmoid(
            output
        ).reshape(-1)[0].item()

    prediction = int(
        probability >= 0.5
    )

    confidence = round(
        max(
            probability,
            1.0 - probability
        ) * 100,
        2
    )

    return {
        "prediction": prediction,
        "probability": round(
            probability,
            4
        ),
        "confidence": confidence,
    }


# ============================================================
# LEGACY REGRESSION
# ============================================================

def predict_regression(
    smiles,
    model_name,
    dataset,
    property_name
):

    graph = mol_to_graph(smiles)

    if graph is None:
        raise ValueError(
            "Invalid SMILES"
        )

    graph = graph.to(DEVICE)

    model = load_model(
        model_name,
        dataset,
        property_name
    )

    with torch.no_grad():

        output = model(
            graph.x,
            graph.edge_index,
            graph.batch
        )

        value = output.reshape(-1)[0].item()

    return {
        "value": round(
            value,
            4
        )
    }


# ============================================================
# UNIVERSAL LEGACY PREDICTOR
# ============================================================

def predict_property(
    smiles,
    model_name,
    dataset,
    property_name,
    task
):

    task = task.lower()

    if task == "classification":

        return predict_classification(
            smiles,
            model_name,
            dataset,
            property_name
        )

    elif task == "regression":

        return predict_regression(
            smiles,
            model_name,
            dataset,
            property_name
        )

    else:

        raise ValueError(
            f"Unknown task: {task}"
        )


# ============================================================
# ============================================================
# V3 NODE FEATURES
# ============================================================
# ============================================================

def encode_v3_node_features(atom):

    atomic_num = atom.GetAtomicNum()
    degree = atom.GetDegree()
    formal_charge = atom.GetFormalCharge()

    hybridization = int(
        atom.GetHybridization()
    )

    aromatic = int(
        atom.GetIsAromatic()
    )

    total_h = atom.GetTotalNumHs()

    implicit_valence = atom.GetImplicitValence()

    explicit_valence = atom.GetExplicitValence()

    chiral_tag = int(
        atom.GetChiralTag()
    )

    ring = int(
        atom.IsInRing()
    )

    features = [
        float(atomic_num),
        float(degree),
        float(formal_charge),
        float(hybridization),
        float(aromatic),
        float(total_h),
        float(implicit_valence),
        float(explicit_valence),
        float(chiral_tag),
        float(ring),
    ]

    if len(features) != V3_NODE_FEATURE_DIM:
        raise RuntimeError(
            "V3 node feature dimension mismatch."
        )

    return features


# ============================================================
# V3 EDGE FEATURES
# ============================================================

def encode_v3_bond_features(bond):

    bond_type = int(
        bond.GetBondTypeAsDouble()
    )

    conjugated = int(
        bond.GetIsConjugated()
    )

    aromatic = int(
        bond.GetIsAromatic()
    )

    stereo = int(
        bond.GetStereo()
    )

    stereo_atoms = bond.GetStereoAtoms()

    if len(stereo_atoms) > 0:
        stereo_atom_1 = 1
    else:
        stereo_atom_1 = 0

    features = [
        float(bond_type),
        float(conjugated),
        float(aromatic),
        float(stereo),
        float(stereo_atom_1),
        0.0,
        1.0,
        0.0,
        0.0,
    ]

    if len(features) != V3_EDGE_FEATURE_DIM:
        raise RuntimeError(
            "V3 edge feature dimension mismatch."
        )

    return features


# ============================================================
# V3 SMILES → GRAPH
# ============================================================
#
# V3 representation:
#
# Node features = 10
# Edge features = 9
#
# This graph is completely separate from the legacy graph.
#
# ============================================================

def smiles_to_v3_graph(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    # --------------------------------------------------------
    # Stereochemistry
    # --------------------------------------------------------

    Chem.AssignStereochemistry(
        mol,
        cleanIt=True,
        force=True
    )

    # --------------------------------------------------------
    # Node features
    # --------------------------------------------------------

    node_features = []

    for atom in mol.GetAtoms():

        node_features.append(
            encode_v3_node_features(atom)
        )

    x = torch.tensor(
        node_features,
        dtype=torch.float
    )

    # --------------------------------------------------------
    # Edges
    # --------------------------------------------------------

    edge_indices = []
    edge_features = []

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        features = encode_v3_bond_features(
            bond
        )

        # Forward edge
        edge_indices.append(
            [i, j]
        )

        edge_features.append(
            features
        )

        # Reverse edge
        edge_indices.append(
            [j, i]
        )

        edge_features.append(
            features
        )

    if len(edge_indices) > 0:

        edge_index = torch.tensor(
            edge_indices,
            dtype=torch.long
        ).t().contiguous()

        edge_attr = torch.tensor(
            edge_features,
            dtype=torch.float
        )

    else:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

        edge_attr = torch.empty(
            (0, V3_EDGE_FEATURE_DIM),
            dtype=torch.float
        )

    # --------------------------------------------------------
    # Final schema validation
    # --------------------------------------------------------

    if x.ndim != 2:
        raise RuntimeError(
            "Invalid V3 node tensor."
        )

    if x.shape[1] != V3_NODE_FEATURE_DIM:
        raise RuntimeError(
            f"Expected {V3_NODE_FEATURE_DIM} "
            f"node features, got {x.shape[1]}."
        )

    if edge_attr.ndim != 2:
        raise RuntimeError(
            "Invalid V3 edge tensor."
        )

    if edge_attr.shape[1] != V3_EDGE_FEATURE_DIM:
        raise RuntimeError(
            f"Expected {V3_EDGE_FEATURE_DIM} "
            f"edge features, got {edge_attr.shape[1]}."
        )

    if edge_index.dtype != torch.long:
        raise RuntimeError(
            "edge_index must be torch.long."
        )

    if not torch.isfinite(x).all():
        raise RuntimeError(
            "V3 node features contain non-finite values."
        )

    if not torch.isfinite(edge_attr).all():
        raise RuntimeError(
            "V3 edge features contain non-finite values."
        )

    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr
    )

    graph.batch = torch.zeros(
        graph.num_nodes,
        dtype=torch.long
    )

    return graph


# ============================================================
# V3 MODEL PATHS
# ============================================================

V3_MODEL_MAP = {
    "V3 GINE": (
        CategoricalBondAwareGIN,
        V3_MODEL_PATH
    ),

    "V3 GAT": (
        V3GAT,
        V3_GAT_MODEL_PATH
    ),

    "V3 GraphSAGE": (
        V3GraphSAGE,
        V3_GRAPHSAGE_MODEL_PATH
    ),
}


# ============================================================
# LOAD SINGLE V3 MODEL
# ============================================================

def load_v3_model(model_name):

    if model_name not in V3_MODEL_MAP:

        raise ValueError(
            f"Unknown V3 model: {model_name}"
        )

    model_class, model_path = V3_MODEL_MAP[
        model_name
    ]

    if not os.path.isfile(model_path):

        raise FileNotFoundError(
            f"Missing V3 model artifact: "
            f"{model_path}"
        )

    # --------------------------------------------------------
    # Model initialization
    # --------------------------------------------------------

    if model_name == "V3 GINE":

        model = model_class(
            node_feature_dim=V3_NODE_FEATURE_DIM,
            edge_feature_dim=V3_EDGE_FEATURE_DIM,
            hidden_dim=V3_HIDDEN_DIM
        )

    elif model_name == "V3 GAT":

        model = model_class(
            node_feature_dim=V3_NODE_FEATURE_DIM,
            hidden_dim=V3_HIDDEN_DIM,
            heads=4
        )

    elif model_name == "V3 GraphSAGE":

        model = model_class(
            node_feature_dim=V3_NODE_FEATURE_DIM,
            hidden_dim=V3_HIDDEN_DIM
        )

    else:

        raise RuntimeError(
            "Unsupported V3 model."
        )

    # --------------------------------------------------------
    # Load state dictionary
    # --------------------------------------------------------

    state_dict = torch.load(
        model_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# LOAD ALL V3 MODELS
# ============================================================

def load_all_v3_models():

    models = {}

    for model_name in V3_MODEL_MAP:

        models[model_name] = load_v3_model(
            model_name
        )

    return models


# ============================================================
# V3 CLASSIFICATION
# ============================================================

def predict_v3_classification(
    smiles,
    model_name
):

    graph = smiles_to_v3_graph(
        smiles
    )

    if graph is None:
        raise ValueError(
            "Invalid SMILES"
        )

    model = load_v3_model(
        model_name
    )

    graph = graph.to(DEVICE)

    with torch.no_grad():

        # Unified V3 interface.
        #
        # GINE uses edge_attr.
        # V3 GAT and V3 GraphSAGE accept
        # edge_attr but intentionally ignore it.

        output = model(
            graph.x,
            graph.edge_index,
            graph.batch,
            graph.edge_attr
        )

        probability = torch.sigmoid(
            output
        ).reshape(-1)[0].item()

    # --------------------------------------------------------
    # Numerical safety
    # --------------------------------------------------------

    if not torch.isfinite(
        torch.tensor(probability)
    ):

        raise RuntimeError(
            f"{model_name} produced "
            "a non-finite probability."
        )

    probability = float(
        max(
            0.0,
            min(
                1.0,
                probability
            )
        )
    )

    # --------------------------------------------------------
    # V3 decision threshold
    # --------------------------------------------------------

    prediction = int(
        probability >= V3_THRESHOLD
    )

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    if prediction == 1:

        confidence = probability * 100.0

    else:

        confidence = (
            1.0 - probability
        ) * 100.0

    return {
        "prediction": prediction,
        "probability": round(
            probability,
            4
        ),
        "confidence": round(
            confidence,
            2
        ),
        "threshold": V3_THRESHOLD,
        "model": model_name,
    }


# ============================================================
# V3 UNIVERSAL PREDICTOR
# ============================================================

def predict_v3_property(
    smiles,
    model_name
):

    return predict_v3_classification(
        smiles,
        model_name
    )


# ============================================================
# PREDICT ALL V3 MODELS
# ============================================================

def predict_all_v3(smiles):

    results = {}

    for model_name in V3_MODEL_MAP:

        try:

            results[model_name] = (
                predict_v3_classification(
                    smiles,
                    model_name
                )
            )

        except Exception as e:

            results[model_name] = {
                "error": str(e)
            }

    return results


# ============================================================
# V3 LABEL
# ============================================================

def v3_toxicity_label(
    prediction
):

    if prediction == 1:
        return "Potentially Toxic"

    return "Low Toxicity"


# ============================================================
# LEGACY LABEL
# ============================================================

def toxicity_label(
    prediction
):

    if prediction == 1:
        return "Potentially Toxic"

    return "Low Toxicity"


# ============================================================
# V3 CONFIDENCE HELPER
# ============================================================

def v3_confidence(
    probability
):

    probability = float(
        probability
    )

    if probability >= V3_THRESHOLD:

        return round(
            probability * 100.0,
            2
        )

    return round(
        (1.0 - probability) * 100.0,
        2
    )


# ============================================================
# V3 THRESHOLD ACCESSOR
# ============================================================

def get_v3_threshold():

    return V3_THRESHOLD


# ============================================================
# V3 MODEL AVAILABILITY
# ============================================================

def v3_model_status():

    status = {}

    for model_name, (
        _model_class,
        model_path
    ) in V3_MODEL_MAP.items():

        status[model_name] = (
            os.path.isfile(model_path)
        )

    return status


# ============================================================
# RANDOM FOREST
# ============================================================

def load_random_forest(
    model_path=V3_RF_PATH
):

    if not os.path.isfile(model_path):

        raise FileNotFoundError(
            f"Random Forest model not found: "
            f"{model_path}"
        )

    return joblib.load(
        model_path
    )


# ============================================================
# RANDOM FOREST PREDICTION
# ============================================================

def predict_random_forest(
    smiles,
    model_path=V3_RF_PATH
):

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        raise ValueError(
            "Invalid SMILES"
        )

    model = load_random_forest(
        model_path
    )

    # Import here to keep the legacy
    # GNN predictor lightweight.
    from rdkit.Chem import AllChem
    import numpy as np

    fingerprint = (
        AllChem.GetMorganFingerprintAsBitVect(
            mol,
            radius=2,
            nBits=2048
        )
    )

    arr = np.zeros(
        (2048,),
        dtype=np.int8
    )

    from rdkit import DataStructs

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        arr
    )

    features = arr.reshape(
        1,
        -1
    )

    probability = model.predict_proba(
        features
    )[0][1]

    probability = float(
        probability
    )

    prediction = int(
        probability >= 0.5
    )

    confidence = round(
        max(
            probability,
            1.0 - probability
        ) * 100.0,
        2
    )

    return {
        "prediction": prediction,
        "probability": round(
            probability,
            4
        ),
        "confidence": confidence,
    }


# ============================================================
# QUICK V3 HEALTH CHECK
# ============================================================

def validate_v3_predictor():

    required = [
        V3_MODEL_PATH,
        V3_GAT_MODEL_PATH,
        V3_GRAPHSAGE_MODEL_PATH,
        V3_CONFIG_PATH,
    ]

    missing = [
        path
        for path in required
        if not os.path.isfile(path)
    ]

    if missing:

        return {
            "status": "FAIL",
            "missing": missing,
        }

    try:

        models = load_all_v3_models()

        test_smiles = "CCO"

        graph = smiles_to_v3_graph(
            test_smiles
        )

        if graph is None:
            raise RuntimeError(
                "V3 test graph construction failed."
            )

        if graph.x.shape[1] != 10:
            raise RuntimeError(
                "V3 node feature validation failed."
            )

        if graph.edge_attr.shape[1] != 9:
            raise RuntimeError(
                "V3 edge feature validation failed."
            )

        results = {}

        with torch.no_grad():

            for model_name, model in models.items():

                output = model(
                    graph.x,
                    graph.edge_index,
                    graph.batch,
                    graph.edge_attr
                )

                probability = torch.sigmoid(
                    output
                ).reshape(-1)[0].item()

                if not 0.0 <= probability <= 1.0:
                    raise RuntimeError(
                        f"{model_name} produced "
                        "invalid probability."
                    )

                results[model_name] = probability

        return {
            "status": "PASS",
            "models": results,
            "node_features": 10,
            "edge_features": 9,
            "threshold": V3_THRESHOLD,
        }

    except Exception as e:

        return {
            "status": "FAIL",
            "error": str(e),
        }


# ============================================================
# END
# ============================================================
