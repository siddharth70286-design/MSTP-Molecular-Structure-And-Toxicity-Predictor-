# MSTP V3 NR-AR — Reproduction Package

This directory contains the scripts and configuration required to inspect the released graph dataset and reproduce the MSTP V3 NR-AR model experiments.

The package supports three graph neural network architectures:

- GraphSAGE
- GINE
- Graph Attention Network (GAT)

## 1. Dataset

The experiment uses a molecular graph dataset containing 7,258 molecular graphs.

| Property | Value |
|---|---:|
| Total graphs | 7,258 |
| Positive samples | 308 |
| Negative samples | 6,950 |
| Positive prevalence | 4.24% |
| Node features | 10 |
| Edge features | 9 |

Each graph contains:

- `x`: Node feature matrix
- `edge_index`: Graph connectivity
- `edge_attr`: Bond/edge feature matrix
- `y`: Binary target label

### Dataset download

The dataset is hosted as a GitHub Release asset:

[Download V3 NR-AR Graph Dataset](https://github.com/siddharth70286-design/MSTP-Molecular-Structure-And-Toxicity-Predictor-/releases/download/v3.0-dataset/v3_nr_ar_graph_dataset.pt)

The dataset verification script automatically downloads the file if it is not already available in the repository's root directory.

**SHA-256 checksum:**

`809c045c1d04ea5061319fa5d658e39172fe6a88b1079b850015b4fec0a57fc4`

## 2. Repository Structure

```text
MSTP-Molecular-Structure-And-Toxicity-Predictor/
│
├── reproduction/
│   ├── config.json
│   ├── requirements.txt
│   ├── dataset_check.py
│   ├── smoke_test.py
│   ├── models.py
│   ├── training.py
│   ├── evaluation.py
│   ├── cross_validation.py
│   └── README.md
│
└── v3_nr_ar_graph_dataset.pt
```

The dataset is downloaded automatically by `dataset_check.py` when necessary.

## 3. Installation

Clone the repository:

```bash
git clone https://github.com/siddharth70286-design/MSTP-Molecular-Structure-And-Toxicity-Predictor-.git

cd MSTP-Molecular-Structure-And-Toxicity-Predictor-
```

Install the required dependencies:

```bash
pip install -r reproduction/requirements.txt
```

PyTorch and PyTorch Geometric must be installed in compatible versions for the execution environment.

## 4. Dataset Verification

Run:

```bash
python reproduction/dataset_check.py
```

This script checks:

- Dataset availability and loading.
- Total graph count.
- Positive and negative sample counts.
- Node and edge feature dimensions.
- Graph connectivity validity.
- Missing or invalid graph attributes.
- Dataset SHA-256 checksum.

## 5. Architecture Smoke Test

Run:

```bash
python reproduction/smoke_test.py
```

This performs basic forward-pass and backward-pass tests for:

- GraphSAGE
- GINE
- GAT

The smoke test verifies that the architectures can process batched molecular graphs and propagate gradients.

## 6. Model Architectures

The reproduction package implements three graph neural network architectures.

### GraphSAGE

- Two SAGEConv layers.
- Hidden dimension: 64.
- ReLU activation.
- Global mean pooling.
- Linear binary classification head.

GraphSAGE uses node features and graph connectivity; it does not directly consume edge attributes.

### GINE

- Two GINEConv layers.
- Hidden dimension: 64.
- Edge feature dimension: 9.
- Trainable epsilon parameters.
- ReLU activation.
- Global mean pooling.
- Linear binary classification head.

GINE incorporates molecular bond features through edge attributes.

### GAT

- Two GATConv layers.
- First layer: 4 attention heads.
- Second layer: 1 attention head.
- Hidden dimension: 64 per head.
- ReLU activation.
- Global mean pooling.
- Linear binary classification head.

GAT uses node features and graph connectivity; it does not directly consume edge attributes in this implementation.

## 7. Training Configuration

The experiment configuration is provided in `config.json`.

| Parameter | Setting |
|---|---:|
| Cross-validation folds | 5 |
| Stratification | Enabled |
| CV random state | 42 |
| Internal validation fraction | 10% |
| Maximum epochs | 100 |
| Early stopping patience | 15 |
| Training batch size | 64 |
| Evaluation batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.00001 |
| Loss function | Weighted BCE with logits |
| Early stopping metric | Validation PR-AUC |

Positive-class weighting is calculated from the training partition to account for class imbalance.

The best model state is selected using validation PR-AUC.

The classification threshold is selected using validation predictions, before evaluating the independent outer test partition.

## 8. Running Five-Fold Cross-Validation

After verifying the dataset and architectures, execute:

```bash
python reproduction/cross_validation.py
```

The script runs five-fold stratified cross-validation for GraphSAGE, GINE and GAT.

For each fold, it:

1. Creates training, validation and independent test partitions.
2. Initializes the selected model.
3. Calculates the positive-class weight.
4. Trains the model using weighted binary cross-entropy.
5. Monitors validation PR-AUC.
6. Applies early stopping.
7. Restores the best validation model state.
8. Selects a classification threshold using validation predictions.
9. Evaluates the independent test partition.
10. Stores out-of-fold predictions and fold-level metrics.

The implementation uses deterministic seed settings where supported. Exact numerical results may vary with software versions, hardware and nondeterministic operations.

## 9. Evaluation Metrics

The evaluation script calculates:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC (Average Precision)
- Matthews Correlation Coefficient (MCC)
- Confusion matrix components (TN, FP, FN, TP)

Fold-level metrics and out-of-fold predictions are exported as CSV files by the cross-validation script.

## 10. Important Scientific Notes

- The dataset contains an imbalanced binary classification target.
- Threshold selection is performed using validation data rather than the outer test data.
- The outer test partition is reserved for independent fold evaluation.
- GraphSAGE and GAT do not directly consume edge attributes in the supplied implementations.
- GINE incorporates edge attributes.
- Re-running experiments may produce numerical differences depending on the execution environment.

This package is intended for research reproducibility and educational use. The models are not validated for clinical, regulatory or safety-critical decision-making.

## Citation and Project

**Project:** Molecular Structure & Toxicity Predictor (MSTP)

**Repository:**  
https://github.com/siddharth70286-design/MSTP-Molecular-Structure-And-Toxicity-Predictor-

**Dataset:** MSTP V3 NR-AR Graph Dataset
