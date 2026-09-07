# ==========================================================
# MOLECULAR STRUCTURE & TOXICITY PREDICTOR V3
# STREAMLIT FRONTEND
# ==========================================================

import streamlit as st
import streamlit.components.v1 as components

import torch
import joblib
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors

import py3Dmol
import requests

# ----------------------------------------------------------
# Legacy model architectures
# ----------------------------------------------------------

from gnn_models import (
    GCN,
    GIN,
    GraphSAGE,
    GAT,
)

# ----------------------------------------------------------
# New unified prediction backend
# ----------------------------------------------------------

from predict import (
    predict_v3_classification,
    predict_all_v3,
    v3_model_status,
    v3_toxicity_label,
    v3_confidence,
    get_v3_threshold,
)


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Molecular Structure & Toxicity Predictor V3",
    page_icon="🧪",
    layout="wide"
)


# ==========================================================
# TITLE
# ==========================================================

st.title(
    "🧪 Molecular Structure & Toxicity Predictor V3"
)

st.markdown(
    """
    **Random Forest + Graph Neural Networks**
    **Supported Models**
    • Random Forest — 200 trees  
    • Existing GCN  
    • Existing GIN  
    • Existing GraphSAGE  
    • Existing GAT  
    • V3 GINE — bond-aware  
    • V3 GAT  
    • V3 GraphSAGE  
    """
)


# ==========================================================
# DEVICE
# ==========================================================

device = torch.device("cpu")


# ==========================================================
# MODEL PATHS
# ==========================================================

RF_PATH = "tox_model_200trees.pkl"

EXISTING_GCN_PATH = "gcn_tox21_nr_ar.pth"
EXISTING_GIN_PATH = "GIN_Tox21_NR-AR.pth"
EXISTING_SAGE_PATH = "GraphSAGE_Tox21_NR-AR.pth"
EXISTING_GAT_PATH = "GAT_Tox21_NR-AR.pth"


# ==========================================================
# LOAD RANDOM FOREST
# ==========================================================

@st.cache_resource
def load_rf():

    try:

        return joblib.load(
            RF_PATH
        )

    except Exception:

        return None


rf_model = load_rf()


# ==========================================================
# LOAD EXISTING GNN MODELS
# ==========================================================
#
# IMPORTANT:
# This section remains unchanged in principle.
#
# These models represent the existing 37-model system.
# Their 5-feature graph representation is preserved.
#
# ==========================================================

@st.cache_resource
def load_existing_models():

    models = {}

    # ------------------------------------------------------
    # GCN
    # ------------------------------------------------------

    try:

        model = GCN()

        checkpoint = torch.load(
            EXISTING_GCN_PATH,
            map_location=device
        )

        model.load_state_dict(
            checkpoint
        )

        model.to(device)
        model.eval()

        models["GCN"] = model

    except Exception:

        pass


    # ------------------------------------------------------
    # GIN
    # ------------------------------------------------------

    try:

        model = GIN()

        checkpoint = torch.load(
            EXISTING_GIN_PATH,
            map_location=device
        )

        model.load_state_dict(
            checkpoint
        )

        model.to(device)
        model.eval()

        models["GIN"] = model

    except Exception:

        pass


    # ------------------------------------------------------
    # GraphSAGE
    # ------------------------------------------------------

    try:

        model = GraphSAGE()

        checkpoint = torch.load(
            EXISTING_SAGE_PATH,
            map_location=device
        )

        model.load_state_dict(
            checkpoint
        )

        model.to(device)
        model.eval()

        models["GraphSAGE"] = model

    except Exception:

        pass


    # ------------------------------------------------------
    # GAT
    # ------------------------------------------------------

    try:

        model = GAT()

        checkpoint = torch.load(
            EXISTING_GAT_PATH,
            map_location=device
        )

        model.load_state_dict(
            checkpoint
        )

        model.to(device)
        model.eval()

        models["GAT"] = model

    except Exception:

        pass


    return models


existing_gnn_models = load_existing_models()


# ==========================================================
# EXISTING GRAPH CONSTRUCTION
# ==========================================================
#
# DO NOT CHANGE THIS.
#
# Legacy models use:
#
# 5 node features
# No edge attributes
#
# ==========================================================

def mol_to_graph(smiles):

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        return None

    x = []

    for atom in mol.GetAtoms():

        x.append([
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetHybridization().real,
            int(atom.GetIsAromatic())
        ])

    x = torch.tensor(
        x,
        dtype=torch.float
    )

    edge_index = []

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        edge_index.append(
            [i, j]
        )

        edge_index.append(
            [j, i]
        )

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

    from torch_geometric.data import Data

    data = Data(
        x=x,
        edge_index=edge_index
    )

    data.batch = torch.zeros(
        data.num_nodes,
        dtype=torch.long
    )

    return data


# ==========================================================
# EXISTING GNN PREDICTION
# ==========================================================

def predict_existing_gnn(
    model,
    smiles
):

    graph = mol_to_graph(
        smiles
    )

    if graph is None:
        return None

    graph = graph.to(
        device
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

    return probability


# ==========================================================
# PREDICT WITH ALL EXISTING GNNs
# ==========================================================

def predict_existing_models(
    smiles
):

    results = {}

    for name, model in existing_gnn_models.items():

        try:

            probability = predict_existing_gnn(
                model,
                smiles
            )

            if probability is not None:

                results[name] = probability

        except Exception:

            continue

    return results


# ==========================================================
# RANDOM FOREST FEATURES
# ==========================================================

def get_rf_features(
    smiles
):

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=2048
    )

    arr = np.zeros(
        (2048,),
        dtype=np.int8
    )

    from rdkit import DataStructs

    DataStructs.ConvertToNumpyArray(
        fp,
        arr
    )

    return arr.reshape(
        1,
        -1
    )


# ==========================================================
# RANDOM FOREST PREDICTION
# ==========================================================

def predict_random_forest(
    smiles
):

    if rf_model is None:
        return None

    features = get_rf_features(
        smiles
    )

    if features is None:
        return None

    probability = rf_model.predict_proba(
        features
    )[0][1]

    return float(
        probability
    )


# ==========================================================
# MOLECULAR INFORMATION
# ==========================================================

def molecular_information(
    mol
):

    info = {}

    info["Molecular Weight"] = round(
        Descriptors.MolWt(mol),
        2
    )

    info["LogP"] = round(
        Descriptors.MolLogP(mol),
        2
    )

    info["TPSA"] = round(
        Descriptors.TPSA(mol),
        2
    )

    info["H Bond Donors"] = (
        Descriptors.NumHDonors(mol)
    )

    info["H Bond Acceptors"] = (
        Descriptors.NumHAcceptors(mol)
    )

    info["Rotatable Bonds"] = (
        Descriptors.NumRotatableBonds(mol)
    )

    return info


# ==========================================================
# NAME → SMILES
# ==========================================================

def name_to_smiles(
    name
):

    try:

        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            + requests.utils.quote(
                name.strip()
            )
            + "/property/CanonicalSMILES/JSON"
        )

        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=20
        )

        if response.status_code != 200:
            return None

        data = response.json()

        properties = (
            data[
                "PropertyTable"
            ][
                "Properties"
            ][0]
        )

        if "CanonicalSMILES" in properties:

            return properties[
                "CanonicalSMILES"
            ]

        return properties.get(
            "ConnectivitySMILES"
        )

    except Exception as e:

        st.error(
            e
        )

        return None


# ==========================================================
# GENERATE 2D IMAGE
# ==========================================================

def generate_2d_image(
    smiles
):

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        return None

    return Draw.MolToImage(
        mol,
        size=(450, 450)
    )


# ==========================================================
# GENERATE 3D VIEWER
# ==========================================================

def generate_3d_html(
    smiles
):

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        return None

    mol = Chem.AddHs(
        mol
    )

    result = AllChem.EmbedMolecule(
        mol,
        AllChem.ETKDG()
    )

    if result != 0:
        return None

    try:

        AllChem.MMFFOptimizeMolecule(
            mol
        )

    except Exception:

        pass

    block = Chem.MolToMolBlock(
        mol
    )

    viewer = py3Dmol.view(
        width=700,
        height=500
    )

    viewer.addModel(
        block,
        "mol"
    )

    viewer.setStyle(
        {
            "stick": {}
        }
    )

    viewer.setBackgroundColor(
        "white"
    )

    viewer.zoomTo()

    return viewer._make_html()


# ==========================================================
# STANDARD PREDICTION LABEL
# ==========================================================

def prediction_label(
    probability
):

    if probability >= 0.5:
        return "Potentially Toxic"

    return "Low Toxicity"


# ==========================================================
# STANDARD CONFIDENCE
# ==========================================================

def confidence(
    probability
):

    return round(
        max(
            probability,
            1 - probability
        ) * 100,
        2
    )


# ==========================================================
# V3 STATUS
# ==========================================================

@st.cache_data
def get_v3_status():

    try:

        return v3_model_status()

    except Exception:

        return {
            "V3 GINE": False,
            "V3 GAT": False,
            "V3 GraphSAGE": False,
        }


v3_status = get_v3_status()


# ==========================================================
# V3 THRESHOLD
# ==========================================================

V3_THRESHOLD = get_v3_threshold()


# ==========================================================
# USER INPUT
# ==========================================================

user_input = st.text_input(
    "Enter Compound Name or SMILES",
    "Caffeine"
)


if user_input:

    # ------------------------------------------------------
    # Resolve input
    # ------------------------------------------------------

    smiles = user_input

    if Chem.MolFromSmiles(
        smiles
    ) is None:

        smiles = name_to_smiles(
            user_input
        )

    if smiles is None:

        st.error(
            "Compound not found."
        )

        st.stop()

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:

        st.error(
            "Invalid molecular structure."
        )

        st.stop()

    st.success(
        f"SMILES : {smiles}"
    )


    # ======================================================
    # STRUCTURE
    # ======================================================

    col1, col2 = st.columns(
        2
    )

    with col1:

        st.subheader(
            "2D Structure"
        )

        img = generate_2d_image(
            smiles
        )

        if img is not None:

            st.image(
                img
            )


    with col2:

        st.subheader(
            "Interactive 3D Structure"
        )

        html = generate_3d_html(
            smiles
        )

        if html is not None:

            components.html(
                html,
                height=500,
                scrolling=False
            )

        else:

            st.warning(
                "3D structure could not be generated."
            )


    # ======================================================
    # RANDOM FOREST
    # ======================================================

    st.divider()

    st.header(
        "Random Forest Prediction"
    )

    rf_probability = predict_random_forest(
        smiles
    )

    if rf_probability is not None:

        st.metric(
            "Prediction",
            prediction_label(
                rf_probability
            )
        )

        st.metric(
            "Probability",
            f"{rf_probability:.4f}"
        )

        st.metric(
            "Confidence",
            f"{confidence(rf_probability)} %"
        )

        st.progress(
            float(
                rf_probability
            )
        )

    else:

        st.warning(
            "200-tree Random Forest model not loaded."
        )


    # ======================================================
    # EXISTING GNNs
    # ======================================================

    st.divider()

    st.header(
        "Existing GNN Predictions"
    )

    existing_results = predict_existing_models(
        smiles
    )

    if len(existing_results) == 0:

        st.warning(
            "No existing GNN models loaded."
        )

    else:

        table = []

        for (
            model_name,
            probability
        ) in existing_results.items():

            table.append({

                "Model": model_name,

                "Prediction": prediction_label(
                    probability
                ),

                "Probability": round(
                    probability,
                    4
                ),

                "Confidence (%)": confidence(
                    probability
                )

            })

        st.dataframe(
            pd.DataFrame(
                table
            ),
            use_container_width=True
        )


    # ======================================================
    # V3 GNNs
    # ======================================================
    #
    # IMPORTANT:
    # All V3 graph construction and inference now comes
    # from predict.py.
    #
    # Streamlit does NOT recreate the V3 graph.
    #
    # ======================================================

    st.divider()

    st.header(
        "V3 GNN Predictions"
    )

    st.caption(
        "V3 uses the validated 10-node-feature / "
        "9-edge-feature molecular representation."
    )

    # ------------------------------------------------------
    # Show artifact availability
    # ------------------------------------------------------

    unavailable = [
        name
        for name, available
        in v3_status.items()
        if not available
    ]

    if len(unavailable) > 0:

        st.warning(
            "Unavailable V3 models: "
            + ", ".join(
                unavailable
            )
        )

    # ------------------------------------------------------
    # Run V3 models
    # ------------------------------------------------------

    try:

        v3_results = predict_all_v3(
            smiles
        )

    except Exception as e:

        v3_results = {}

        st.error(
            f"V3 prediction failed: {e}"
        )


    # ------------------------------------------------------
    # Display V3 results
    # ------------------------------------------------------

    valid_v3_results = {}

    for model_name, result in v3_results.items():

        if (
            isinstance(result, dict)
            and "error" not in result
        ):

            valid_v3_results[
                model_name
            ] = result


    if len(valid_v3_results) == 0:

        st.warning(
            "No V3 GNN predictions available."
        )

    else:

        table = []

        for (
            model_name,
            result
        ) in valid_v3_results.items():

            probability = result[
                "probability"
            ]

            prediction = result[
                "prediction"
            ]

            table.append({

                "Model": model_name,

                "Prediction": v3_toxicity_label(
                    prediction
                ),

                "Probability": probability,

                "Threshold": V3_THRESHOLD,

                "Confidence (%)": v3_confidence(
                    probability
                )

            })

        st.dataframe(
            pd.DataFrame(
                table
            ),
            use_container_width=True
        )


        # --------------------------------------------------
        # Individual V3 model cards
        # --------------------------------------------------

        st.subheader(
            "V3 Model Details"
        )

        columns = st.columns(
            len(valid_v3_results)
        )

        for column, (
            model_name,
            result
        ) in zip(
            columns,
            valid_v3_results.items()
        ):

            probability = result[
                "probability"
            ]

            prediction = result[
                "prediction"
            ]

            with column:

                st.markdown(
                    f"### {model_name}"
                )

                st.metric(
                    "Prediction",
                    v3_toxicity_label(
                        prediction
                    )
                )

                st.metric(
                    "Probability",
                    f"{probability:.4f}"
                )

                st.metric(
                    "Confidence",
                    f"{v3_confidence(probability)} %"
                )

                st.progress(
                    float(
                        probability
                    )
                )

                st.caption(
                    f"Decision threshold: "
                    f"{V3_THRESHOLD}"
                )


    # ======================================================
    # MOLECULAR PROPERTIES
    # ======================================================

    st.divider()

    st.header(
        "Molecular Properties"
    )

    properties = molecular_information(
        mol
    )

    st.dataframe(

        pd.DataFrame(
            properties.items(),
            columns=[
                "Property",
                "Value"
            ]
        ),

        use_container_width=True
    )


    # ======================================================
    # FOOTER
    # ======================================================

    st.divider()

    st.info(
        "Version 3 • Random Forest (200 trees) + "
        "Existing GCN + Existing GIN + Existing GraphSAGE + "
        "Existing GAT + V3 GINE + V3 GAT + V3 GraphSAGE"
    )
