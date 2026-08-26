# 🧪 Molecular Structure & Toxicity Predictor — MSTP V3

> **An AI-assisted cheminformatics platform for molecular analysis, visualization, and comparative toxicity prediction.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python\&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C?logo=pytorch\&logoColor=white)]()
[![PyG](https://img.shields.io/badge/PyG-2.6.1-3C2179)]()
[![RDKit](https://img.shields.io/badge/RDKit-2023.09.6-0B6E4F)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36.0-FF4B4B?logo=streamlit\&logoColor=white)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)]()

**MSTP V3** integrates classical machine learning, Graph Neural Networks (GNNs), RDKit-based molecular informatics, compound-name resolution, and interactive molecular visualization into a single browser-based application.

The project is designed for **cheminformatics, computational chemistry, molecular AI research, education, and comparative evaluation of molecular prediction architectures.**

---

## 🌐 Live Demo

### Hugging Face Spaces

**[Launch MSTP V3 →](https://huggingface.co/spaces/ShiddharthTiwari11/molecular-structure-predictor)**

Users can enter either a **compound name or SMILES** and obtain molecular structures, descriptors, 2D/3D visualizations, and comparative model predictions.

---

## ✨ Features

| Capability                   | MSTP V3                           |
| ---------------------------- | --------------------------------- |
| Compound name resolution     | PubChem                           |
| SMILES validation            | RDKit                             |
| 2D visualization             | RDKit                             |
| 3D visualization             | RDKit + py3Dmol                   |
| Molecular descriptors        | RDKit                             |
| Classical ML                 | Random Forest                     |
| Graph Neural Networks        | GCN, GIN, GAT, GraphSAGE, GINE    |
| V3 bond-aware representation | ✅                                 |
| Comparative predictions      | ✅                                 |
| Batched GNN inference        | ✅                                 |
| Production validation        | ✅                                 |
| Deployment                   | Streamlit + Docker + Hugging Face |

---

# 🧠 Model Architecture

MSTP combines a classical molecular fingerprint model with multiple graph-based architectures.

## Random Forest

The classical baseline uses:

* **200 trees**
* **Morgan fingerprints**
* Radius: **2**
* Fingerprint length: **2048 bits**

Model artifact:

```text
tox_model_200trees.pkl
```

---

## Existing GNN Pipeline

The original graph models use a **5-dimensional atom representation**:

```text
Atomic number
Atom degree
Formal charge
Hybridization
Aromaticity
```

Supported architectures:

* GCN
* GIN
* GraphSAGE
* GAT

These models are retained for compatibility with the existing MSTP model pipeline.

---

# 🧬 V3 Graph Neural Network Pipeline

MSTP V3 introduces a richer molecular representation with **10 atom features** and **9 bond features**.

### Node representation — 10 features

1. Atomic number
2. Degree
3. Formal charge
4. Hybridization
5. Aromaticity
6. Total hydrogen count
7. Implicit valence
8. Explicit valence
9. Chiral tag
10. Ring membership

### Edge representation — 9 features

The V3 bond representation captures fixed molecular bond and stereochemical information including:

* Bond type
* Conjugation
* Aromaticity
* Stereo information
* Stereo-atom information
* Additional fixed representation fields used by the production pipeline

Forward and reverse molecular edges are explicitly represented.

---

## V3 Models

### GINE

```text
10 Node Features
       ↓
   GINEConv
       ↓
64 Hidden Dimensions
       ↓
   GINEConv
       ↓
64 Hidden Dimensions
       ↓
Global Mean Pooling
       ↓
Linear Classifier
```

Unlike the V3 GAT and GraphSAGE models, GINE directly consumes the **9-dimensional bond representation**.

Artifact:

```text
v3_model.pt
```

### GAT

```text
10 Node Features
       ↓
     GATConv
    64 × 4 heads
       ↓
     GATConv
    64 × 4 heads
       ↓
Global Mean Pooling
       ↓
Linear Classifier
```

Artifact:

```text
v3_gat_model.pt
```

### GraphSAGE

```text
10 Node Features
       ↓
    SAGEConv
       ↓
64 Hidden Dimensions
       ↓
    SAGEConv
       ↓
64 Hidden Dimensions
       ↓
Global Mean Pooling
       ↓
Linear Classifier
```

Artifact:

```text
v3_graphsage_model.pt
```

---

# 🎯 V3 Decision Threshold

The V3 production pipeline uses a decision threshold of:

> **0.94**

```text
Probability ≥ 0.94  → Potentially Toxic
Probability < 0.94  → Low Toxicity
```

The threshold is model-specific and should **not** be interpreted as a clinically or experimentally calibrated probability of real-world toxicity.

---

# 📊 Dataset

MSTP V3 is supported by a large curated master molecular dataset containing:

| Metric                      |         Value |
| --------------------------- | ------------: |
| Molecular records           | **2,669,958** |
| Unique molecular structures |   **67,271+** |
| Source datasets             |        **10** |

The master dataset was constructed through a molecular data-engineering workflow involving:

**Extraction → Parsing → Validation → Standardization → Cleaning → Denoising → Duplicate handling → Label processing → Integration → Quality control**

Importantly, **2.67 million records does not represent 2.67 million unique molecules**. Multiple records can correspond to the same molecular structure across different source datasets and prediction tasks.

## Source Datasets

| Dataset       |       Records |
| ------------- | ------------: |
| ToxCast       |     1,535,080 |
| BACE          |       898,722 |
| Tox21         |        85,777 |
| HIV           |        82,254 |
| SIDER         |        38,529 |
| ESOL          |        10,152 |
| Lipophilicity |         8,400 |
| BBBP          |         6,150 |
| ClinTox       |         2,968 |
| FreeSolv      |         1,926 |
| **Total**     | **2,669,958** |

---

# 🧬 V3 NR-AR Graph Dataset

The V3 NR-AR pipeline uses a separate curated graph dataset:

```text
v3_nr_ar_graph_dataset.pt
```

Validated production artifact:

* **7,258 molecular graphs**
* **10 node features**
* **9 edge features**

This dataset is **separate from the full 2.67-million-record master dataset**.

---

# 🔬 Molecular Analysis

MSTP uses RDKit for molecular parsing and descriptor calculation.

### Descriptors

* Molecular Weight
* LogP
* Topological Polar Surface Area (TPSA)
* Hydrogen Bond Donors
* Hydrogen Bond Acceptors
* Rotatable Bonds

### Visualization

**2D:** RDKit molecular depiction

**3D:** RDKit + ETKDG conformer generation + MMFF optimization where available + py3Dmol

Generated 3D conformations are computational estimates and are not necessarily experimentally observed structures.

---

# 🏗️ Application Pipeline

```text
                    User Input
                       │
             ┌─────────┴─────────┐
             │                   │
       Compound Name           SMILES
             │                   │
       PubChem Resolution        │
             │                   │
             └─────────┬─────────┘
                       ↓
                RDKit Validation
                       ↓
               Molecular Graph
                       │
          ┌────────────┼────────────┐
          ↓            ↓            ↓
         2D           3D       Descriptors
          │            │            │
          └────────────┼────────────┘
                       ↓
               Prediction Layer
                       │
          ┌────────────┴────────────┐
          ↓                         ↓
    Random Forest              GNN Pipeline
                                  │
                   ┌──────────────┼──────────────┐
                   ↓              ↓              ↓
                 GINE            GAT        GraphSAGE
                   │              │              │
                   └──────────────┼──────────────┘
                                  ↓
                       Comparative Results
```

---

# 🔍 Production Validation

The V3 production pipeline includes automated validation of the model and graph artifacts.

### Artifact checks

```text
v3_model.pt
v3_gat_model.pt
v3_graphsage_model.pt
v3_nr_ar_graph_dataset.pt
v3_config.json
tox_model_200trees.pkl
```

### Configuration checks

```text
Node features       = 10
Edge features       = 9
Hidden dimension    = 64
GINE layers         = 2
Decision threshold  = 0.94
```

### Inference checks

The validation pipeline verifies:

* Graph count and feature dimensions
* Edge-index datatype
* Finite graph features
* Valid output shapes
* Probability ranges
* Successful batched inference
* Deterministic repeated inference

---

# 📂 Repository Structure

```text
Molecular-Structure-Toxicity-Predictor/
│
├── streamlit_app.py
├── predict.py
├── gnn_models.py
├── requirements.txt
├── Dockerfile
├── README.md
│
├── tox_model_200trees.pkl
│
├── v3_model.pt
├── v3_gat_model.pt
├── v3_graphsage_model.pt
├── v3_config.json
├── v3_nr_ar_graph_dataset.pt
│
└── .gitattributes
```

Large model and dataset artifacts are managed using **Git LFS** where applicable.

---

# ⚙️ Installation

### 1. Clone

```bash
git clone https://github.com/siddharth70286_design/MSTP-Molscular-Strycture-And-Toxicuty-Predictir.git
cd Molecular-Structure-Toxicity-Predictor
```

### 2. Create environment

```bash
python -m venv venv
```

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run

```bash
streamlit run streamlit_app.py
```

---

# 🐳 Docker

The project includes a Docker configuration based on:

```text
python:3.10-slim
```

The application is configured for **port 7860**:

```bash
streamlit run streamlit_app.py \
    --server.port=7860 \
    --server.address=0.0.0.0
```

This configuration supports deployment on container-based platforms such as Hugging Face Spaces.

---

# 📦 Environment

| Dependency        | Version  |
| ----------------- | -------- |
| Python            | 3.10     |
| PyTorch           | 2.3.1    |
| PyTorch Geometric | 2.6.1    |
| RDKit             | 2023.9.6 |
| scikit-learn      | 1.4.2    |
| NumPy             | 1.26.4   |
| Pandas            | 2.2.2    |
| Streamlit         | 1.36.0   |

See `requirements.txt` for the complete dependency specification.

---

# 🔬 Scientific Interpretation

MSTP V3 is intended as a **computational research and educational platform**.

Model predictions should be interpreted as outputs of trained computational systems rather than experimentally verified toxicity measurements.

Prediction reliability depends on factors including:

* Training data
* Molecular representation
* Model architecture
* Decision threshold
* Dataset distribution
* Applicability domain
* Model validation
* Chemical context

Different architectures may produce different predictions for the same molecule. Such differences are part of the comparative design of MSTP and should not automatically be interpreted as evidence that one model is correct.

---

# ⚠️ Limitations & Responsible Use

MSTP V3 should **not** be used as the sole basis for:

* Clinical decisions
* Medical diagnosis
* Regulatory decisions
* Safety certification
* Drug approval
* Experimental risk assessment

Computational predictions should be independently evaluated and, where necessary, supported by experimental and domain-specific validation.

---

# 🔮 Future Development

Planned or potential V4 directions include:

* Additional molecular property prediction tasks
* Expanded molecular datasets
* Probability calibration
* Explainable AI and substructure attribution
* Applicability-domain analysis
* Advanced graph architectures
* Hybrid molecular representations
* Stronger external validation
* Additional experimentally validated datasets

---

# 📚 Research

A related MSTP research/preprint record is available through **ChemRxiv**.

The developer also works on independent computational chemistry and chemical-process research projects. These projects are separate from the MSTP toxicity-prediction pipeline.

---

# 👨‍🔬 Developer

**Shiddharth Tiwari**
B.Sc. Chemistry
KJ Somaiya College of Science and Commerce, Mumbai

### Research Interests

Cheminformatics · Computational Chemistry · Molecular AI · Graph Neural Networks · Drug Discovery · Scientific Software Development · Machine Learning for Chemistry

**LinkedIn:**
https://www.linkedin.com/in/shiddharthcheminformatics30

---

# ⭐ Project Philosophy

> **Put multiple computational approaches on the table and allow the evidence to speak for itself.**

MSTP V3 does not assume that a single model architecture is universally superior.

Instead, the platform brings together **classical machine learning, established GNN architectures, bond-aware graph representations, molecular descriptors, visualization, and validated inference** within one application.

This allows researchers, students, and developers to inspect the computational outputs and determine their usefulness for a particular scientific context.

---

# 🤝 Contributing & Feedback

Scientific criticism, reproducibility checks, implementation feedback, model evaluation, and research collaboration are welcome.

Please report implementation or scientific issues through the project's GitHub issue tracker.

---

# 📄 License

This project is released under the **MIT License**.

---

## ⚠️ Disclaimer

MSTP V3 is provided for research and educational purposes. No guarantee is made regarding the accuracy, completeness, reliability, or suitability of its predictions for any specific scientific, medical, industrial, or regulatory purpose.

Users are responsible for independently validating computational predictions before making consequential decisions.
