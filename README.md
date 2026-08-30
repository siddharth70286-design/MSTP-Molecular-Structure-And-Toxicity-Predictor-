Here is a restructured README that reflects the actual state of the project: rigorous, honest, and suitable for a research portfolio. It leads with the validated result, clearly separates main findings from exploratory benchmarks, and states limitations without fluff.

---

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
- A bond-aware graph representation (V3) with 10 node features and 9 edge features
- Streamlit-based interactive application with Docker/Hugging Face deployment

The project is intended for **research and educational purposes**, specifically for benchmarking graph-based molecular representations on small, imbalanced toxicity datasets.

---

## Main Result (V3 NR-AR Toxicity Prediction)

We curated a dedicated graph dataset from the Tox21 NR-AR endpoint: **7,258 molecules**, **308 positives (4.24%)**, with no duplicate graphs or cross-fold leakage.

**Primary model:** V3 GraphSAGE (bond-aware, 10 node / 9 edge features)

**Evaluation:** 5-fold out-of-fold cross-validation, metrics reported as mean ± SD.

| Metric | Value |
|--------|-------|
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

**Statistical significance:** Paired bootstrap (5,000 resamples) showed PR-AUC improvement of V3 GraphSAGE over structural baseline = +0.0719 (95% CI: +0.0281 to +0.1128, p = 0.0012). ROC-AUC difference was not significant (p = 0.9376).

**Ablation:** Removing node features reduced PR-AUC to 0.0337; removing edge features reduced it to 0.0647. Both node and edge information contribute substantially.

**Calibration:** Raw model probabilities are overconfident (e.g., predictions in 0.9–1.0 range had only ~66% observed positive rate). Probability outputs should **not** be interpreted as true likelihoods.

---

## Exploratory Benchmark: Legacy GNNs on Public Datasets

To provide context, we also evaluated standard GNN architectures (GCN, GIN, GraphSAGE, GAT) on several MoleculeNet datasets. These models used a simpler 5‑node representation and were cross-validated (5‑fold). Results are **exploratory** and show that most tasks remain difficult for these architectures with current settings.

| Task | Type | Best Model | ROC-AUC | PR-AUC | F1 | Verdict |
|------|------|-----------|---------|--------|----|---------|
| BBBP | Class. | GraphSAGE | 0.713 ± 0.022 | 0.878 ± 0.014 | 0.802 ± 0.010 | **Moderate** |
| BACE | Class. | GAT | 0.601 ± 0.042 | 0.531 ± 0.042 | 0.625 ± 0.027 | Weak |
| SIDER | Class. | GraphSAGE | 0.651 ± 0.038 | 0.628 ± 0.041 | 0.672 ± 0.023 | Weak |
| Tox21 (NR-AR) | Class. | GIN | 0.794 ± 0.028 | 0.364 ± 0.093 | 0.430 ± 0.063 | Weak (superseded by V3) |
| ClinTox | Class. | GAT | 0.838 ± 0.045 | 0.251 ± 0.037 | 0.279 ± 0.014 | Poor |
| HIV | Class. | GIN | 0.717 ± 0.016 | 0.136 ± 0.013 | 0.159 ± 0.008 | Very poor |
| ESOL | Reg. | GAT | — | — | — | R² = 0.505 ± 0.047 (Moderate) |
| FreeSolv | Reg. | GraphSAGE | — | — | — | R² = 0.169 ± 0.065 (Poor) |
| Lipophilicity | Reg. | GAT | — | — | — | R² = 0.184 ± 0.007 (Poor) |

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
git clone https://github.com/<your-username>/Molecular-Structure-Toxicity-Predictor.git
cd Molecular-Structure-Toxicity-Predictor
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

```
Molecular-Structure-Toxicity-Predictor/
├── streamlit_app.py          # Main Streamlit application
├── predict.py                # Inference pipeline
├── gnn_models.py             # GNN model definitions
├── requirements.txt
├── Dockerfile
├── README.md
├── tox_model_200trees.pkl    # Random Forest baseline
├── v3_model.pt               # V3 GINE
├── v3_gat_model.pt           # V3 GAT
├── v3_graphsage_model.pt     # V3 GraphSAGE
├── v3_config.json            # Configuration
└── v3_nr_ar_graph_dataset.pt # Curated NR-AR dataset
```

Large files use Git LFS where applicable.

---

## Limitations and Responsible Use

- **Not for production or safety-critical use.** This tool is a research prototype.
- **No external validation.** All results are from internal cross-validation. Generalization to new chemical space is unknown.
- **Overconfident probabilities.** Calibration is not yet performed; do not interpret output probabilities as true risk.
- **Small positive class.** Toxicity dataset has only 308 positives; performance estimates have wide confidence intervals.
- **Regression models are unreliable.** Do not use for solubility or lipophilicity estimation.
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

---

This README accurately reflects the current state of the project, highlights the main scientifically validated result, and clearly separates exploratory benchmarks. It avoids overselling and provides the necessary caveats for responsible use.