# Molecular Structure & Toxicity Predictor (MSTP V3)

A cheminformatics research platform for molecular analysis, visualization, and comparative evaluation of graph neural network (GNN) models for toxicity prediction.

**Note:** This project is a research prototype. It is **not** a validated toxicity screening tool and must not be used for clinical, regulatory, or safety-critical decisions.

---

## Overview

MSTP V3 integrates:

- Compound name resolution via PubChem
- SMILES validation and descriptor calculation with RDKit
- 2D and 3D molecular visualization
- Classical Random Forest baseline
- Multiple GNN architectures (GCN, GIN, GraphSAGE, GAT, GINE) for molecular property prediction
- A V3 molecular graph representation with 10 node features and 9 edge features
- Streamlit-based interactive application with Docker/Hugging Face deployment

The project is intended for **research and educational purposes**, specifically for benchmarking graph-based molecular representations on small, imbalanced toxicity datasets.

---

## Main Result — V3 NR-AR Toxicity Prediction

We curated a dedicated graph dataset from the Tox21 NR-AR endpoint: **7,258 molecules**, including **308 positive samples (4.24%)**.

**Primary model:** V3 GraphSAGE.

**Evaluation:** Five-fold out-of-fold cross-validation, with metrics reported as mean ± standard deviation.

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7980 ± 0.0202 |
| PR-AUC | 0.4389 ± 0.0880 |
| PR-AUC / prevalence baseline | 10.34× |
| F1 @ threshold 0.82 | 0.5441 ± 0.0866 |
| MCC @ threshold 0.82 | 0.5371 ± 0.0844 |
| Balanced Accuracy @ 0.82 | 0.7253 ± 0.0180 |

**Comparison to non-GNN baselines (PR-AUC):**

- Structural baseline: 0.3669
- Topology-only baseline: 0.1975
- Prevalence baseline: 0.0424

**Statistical significance:** Paired bootstrap (5,000 resamples) showed a PR-AUC improvement of V3 GraphSAGE over the structural baseline of +0.0719 (95% CI: +0.0281 to +0.1128, p = 0.0012). The ROC-AUC difference was not significant (p = 0.9376).

**Ablation:** Removing node features reduced PR-AUC to 0.0337; removing edge features reduced it to 0.0647.

**Calibration:** Raw model probabilities are overconfident. Predictions in the 0.9–1.0 range had approximately 66% observed positive rate. Probability outputs should **not** be interpreted as true likelihoods.

**Architecture clarification:** The V3 graph representation contains 10 node features and 9 edge features. GraphSAGE and GAT use node features and graph connectivity, whereas GINE additionally incorporates edge features.

---

## V3 Dataset

The curated NR-AR graph dataset is available as a GitHub Release asset.

<|endoftext|> 
[Download V3 NR-AR Graph Dataset](https://github.com/siddharth70286-design/MSTP-Molecular-Structure-And-Toxicity-Predictor-/releases/download/v3.0-dataset/v3_nr_ar_graph_dataset.pt)

Dataset properties:

| Property | Value |
|---|---:|
| Total molecular graphs | 7,258 |
| Positive samples | 308 |
| Negative samples | 6,950 |
| Positive prevalence | 4.24% |
| Node feature dimension | 10 |
| Edge feature dimension | 9 |

**SHA-256:**

`809c045c1d04ea5061319fa5d658e39172fe6a88b1079b850015b4fec0a57fc4`

---

## Reproduction

A dedicated reproduction package is available in the [`reproduction/`](reproduction/) directory.

It contains:

- Dataset integrity verification
- GraphSAGE, GINE and GAT model implementations
- Training and evaluation utilities
- Five-fold cross-validation implementation
- Configuration file
- Architecture smoke tests
- Reproduction instructions

### Quick start

Clone the repository:

```bash
git clone https://github.com/siddharth70286-design/MSTP-Molecular-Structure-And-Toxicity-Predictor-.git

cd MSTP-Molecular-Structure-And-Toxicity-Predictor-
```

Install reproduction dependencies:

```bash
pip install -r reproduction/requirements.txt
```

Verify the dataset:

```bash
python reproduction/dataset_check.py
```

Run architecture smoke tests:

```bash
python reproduction/smoke_test.py
```

Run the five-fold experiments:

```bash
python reproduction/cross_validation.py
```

For detailed instructions, configuration information, and methodology, see the [Reproduction README](reproduction/README.md).

**Reproducibility note:** The supplied scripts implement the recovered experimental configuration. Exact numerical reproduction should be assessed against the original experimental code and may vary with software versions, hardware, and nondeterministic operations.

---

## Exploratory Benchmark: Legacy GNNs on Public Datasets

To provide context, we also evaluated standard GNN architectures (GCN, GIN, GraphSAGE, GAT) on several MoleculeNet datasets. These models used a simpler 5-node representation and were cross-validated (5-fold). Results are **exploratory** and show that most tasks remain difficult for these architectures with current settings.

| Task | Type | Best Model | ROC-AUC | PR-AUC | F1 | Verdict |
|---|---|---|---:|---:|---:|---|
| BBBP | Class. | GraphSAGE | 0.713 ± 0.022 | 0.878 ± 0.014 | 0.802 ± 0.010 | Moderate |
| BACE | Class. | GAT | 0.601 ± 0.042 | 0.531 ± 0.042 | 0.625 ± 0.027 | Weak |
| SIDER | Class. | GraphSAGE | 0.651 ± 0.038 | 0.628 ± 0.041 | 0.672 ± 0.023 | Weak |
| Tox21 (NR-AR) | Class. | GIN | 0.794 ± 0.028 | 0.364 ± 0.093 | 0.430 ± 0.063 | Weak (superseded by V3) |
| ClinTox | Class. | GAT | 0.838 ± 0.045 | 0.251 ± 0.037 | 0.279 ± 0.014 | Poor |
| HIV | Class. | GIN | 0.717 ± 0.016 | 0.136 ± 0.013 | 0.159 ± 0.008 | Very poor |
| ESOL | Reg. | GAT | — | — | R² = 0.505 ± 0.047 | Moderate |
| FreeSolv | Reg. | GraphSAGE | — | — | R² = 0.169 ± 0.065 | Poor |
| Lipophilicity | Reg. | GAT | — | — | R² = 0.184 ± 0.007 | Poor |

**Interpretation:** Only BBBP shows acceptable classification performance. Regression tasks are generally not reliable. These legacy models are retained for comparative research but are not recommended for practical use.

---

## Features

- Enter compound name (via PubChem) or SMILES
- 2D/3D visualization (RDKit, py3Dmol)
- Molecular descriptors (MW, LogP, TPSA, HBD, HBA, rotatable bonds)
- Predictions from multiple models (Random Forest, V3 GNNs, legacy GNNs)
- Side-by-side comparison of model outputs
- Model performance summaries (under development)

---

## Installation

### Clone repository

```bash
git clone https://github.com/siddharth70286-design/MSTP-Molecular-Structure-And-Toxicity-Predictor-.git

cd MSTP-Molecular-Structure-And-Toxicity-Predictor-
```

### Set up environment

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### Run application

```bash
streamlit run streamlit_app.py
```

---

## Docker Deployment

A Dockerfile is included. The app runs on port 7860:

```bash
docker build -t mstp-v3 .
docker run -p 7860:7860 mstp-v3
```

---

## Repository Structure

```text
MSTP-Molecular-Structure-And-Toxicity-Predictor-/
├── assets/
├── reproduction/
│   ├── README.md
│   ├── config.json
│   ├── requirements.txt
│   ├── dataset_check.py
│   ├── smoke_test.py
│   ├── models.py
│   ├── training.py
│   ├── evaluation.py
│   └── cross_validation.py
├── streamlit_app.py
├── predict.py
├── requirements.txt
├── Dockerfile
├── tox_model_200trees.pkl
├── v3_model.pt
├── v3_gat_model.pt
├── v3_graphsage_model.pt
├── v3_config.json
└── README.md
```

The V3 NR-AR graph dataset is distributed separately through the GitHub Release linked above.

---

## Limitations and Responsible Use

- **Not for production or safety-critical use.** This tool is a research prototype.
- **No external validation.** The reported results are based on internal cross-validation. Generalization to new chemical space is unknown.
- **Overconfident probabilities.** Calibration is not yet performed; do not interpret output probabilities as true risk.
- **Small positive class.** The toxicity dataset has only 308 positives; performance estimates have uncertainty.
- **Regression models are unreliable.** Do not use them for practical solubility or lipophilicity estimation.
- **Predictions may vary across models.** Disagreement is expected and does not indicate correctness.

---

## Contributing

Scientific feedback, reproducibility checks, and collaboration are welcome. Please open an issue or pull request on GitHub.

---

## License

MIT License.

---

## Disclaimer

MSTP V3 is provided for research and educational purposes only. No guarantee is made regarding the accuracy or suitability of its predictions for any specific purpose. Users are solely responsible for validating results before any consequential use.
