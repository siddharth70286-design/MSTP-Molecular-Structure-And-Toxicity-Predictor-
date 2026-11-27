
# ============================================================
# MSTP V3 NR-AR — FIVE-FOLD CROSS-VALIDATION
# File: reproduction/cross_validation.py
# ============================================================

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from models import V3GraphSAGE, V3GINE, V3GAT

from training import (
    train_one_epoch,
    evaluate_validation,
    predict_probabilities
)

from evaluation import (
    calculate_metrics,
    find_best_threshold,
    select_threshold
)


# ------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent

with open(BASE_DIR / "config.json", "r") as file:
    CONFIG = json.load(file)

DATASET_PATH = (
    REPO_ROOT /
    CONFIG["dataset"]["filename"]
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# ------------------------------------------------------------
# 2. RANDOM SEED CONTROL
# ------------------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------------------

def load_graph_dataset():

    print("\nLoading NR-AR graph dataset...")

    try:
        graphs = torch.load(
            DATASET_PATH,
            map_location="cpu",
            weights_only=False
        )
    except TypeError:
        graphs = torch.load(
            DATASET_PATH,
            map_location="cpu"
        )

    labels = np.array([
        int(graph.y.item())
        for graph in graphs
    ])

    print("Total graphs:", len(graphs))
    print("Positive samples:", int(labels.sum()))
    print("Negative samples:", int(len(labels) - labels.sum()))

    return graphs, labels


# ------------------------------------------------------------
# 4. MODEL FACTORY
# ------------------------------------------------------------

def create_model(model_name):

    if model_name == "GraphSAGE":

        model = V3GraphSAGE(
            node_features=10,
            hidden=64
        )

    elif model_name == "GINE":

        model = V3GINE(
            node_features=10,
            hidden=64,
            edge_dim=9
        )

    elif model_name == "GAT":

        model = V3GAT(
            node_features=10,
            hidden=64
        )

    else:

        raise ValueError(
            f"Unknown architecture: {model_name}"
        )

    return model.to(DEVICE)


# ------------------------------------------------------------
# 5. MODEL-SPECIFIC SEEDS
# ------------------------------------------------------------

def get_fold_seed(model_name, fold_number):

    # GraphSAGE recorded seeds: 43, 44, 45, 46, 47.
    if model_name == "GraphSAGE":
        return 42 + fold_number

    # GINE and GAT recorded seeds: 42, 43, 44, 45, 46.
    return 41 + fold_number


# ------------------------------------------------------------
# 6. MODEL-SPECIFIC THRESHOLD SELECTION
# ------------------------------------------------------------

def choose_threshold(model_name, y_true, y_prob):

    if model_name == "GINE":

        return select_threshold(
            y_true,
            y_prob
        )

    return find_best_threshold(
        y_true,
        y_prob
    )


# ------------------------------------------------------------
# 7. RUN FIVE-FOLD CROSS-VALIDATION
# ------------------------------------------------------------

def run_cross_validation(model_name, graphs, labels):

    print("\n" + "=" * 75)
    print(f"STARTING FIVE-FOLD CV: {model_name}")
    print("=" * 75)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    epochs = CONFIG["training"]["epochs"]
    patience = CONFIG["training"]["patience"]

    train_batch_size = CONFIG["training"]["train_batch_size"]
    eval_batch_size = CONFIG["training"]["evaluation_batch_size"]

    learning_rate = CONFIG["training"]["learning_rate"]
    weight_decay = CONFIG["training"]["weight_decay"]

    oof_predictions = np.full(
        len(graphs),
        np.nan,
        dtype=float
    )

    oof_fold = np.full(
        len(graphs),
        -1,
        dtype=int
    )

    fold_results = []

    # --------------------------------------------------------
    # FOLD LOOP
    # --------------------------------------------------------

    for fold_number, (train_val_idx, test_idx) in enumerate(
        cv.split(np.zeros(len(labels)), labels),
        start=1
    ):

        print("\n" + "-" * 65)
        print(f"{model_name} — FOLD {fold_number}/5")
        print("-" * 65)

        fold_seed = get_fold_seed(
            model_name,
            fold_number
        )

        set_seed(fold_seed)

        # ----------------------------------------------------
        # INTERNAL TRAIN / VALIDATION SPLIT
        # ----------------------------------------------------

        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.10,
            stratify=labels[train_val_idx],
            random_state=42 + fold_number
        )

        print(
            f"Train: {len(train_idx)} "
            f"(positive={int(labels[train_idx].sum())})"
        )

        print(
            f"Val  : {len(val_idx)} "
            f"(positive={int(labels[val_idx].sum())})"
        )

        print(
            f"Test : {len(test_idx)} "
            f"(positive={int(labels[test_idx].sum())})"
        )

        # ----------------------------------------------------
        # DATA LOADERS
        # ----------------------------------------------------

        train_dataset = Subset(
            graphs,
            train_idx.tolist()
        )

        val_dataset = Subset(
            graphs,
            val_idx.tolist()
        )

        test_dataset = Subset(
            graphs,
            test_idx.tolist()
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            shuffle=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=eval_batch_size,
            shuffle=False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            shuffle=False
        )

        # ----------------------------------------------------
        # POSITIVE CLASS WEIGHT
        # ----------------------------------------------------

        positive = int(labels[train_idx].sum())
        negative = len(train_idx) - positive

        if positive == 0:
            raise ValueError(
                "Training fold contains no positive samples."
            )

        pos_weight = torch.tensor(
            [negative / positive],
            dtype=torch.float32,
            device=DEVICE
        )

        print("Positive class weight:", pos_weight.item())

        criterion = torch.nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )

        # ----------------------------------------------------
        # MODEL AND OPTIMIZER
        # ----------------------------------------------------

        model = create_model(model_name)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        best_val_pr_auc = -float("inf")
        best_epoch = 0
        best_state = None
        patience_counter = 0

        # ----------------------------------------------------
        # TRAINING AND EARLY STOPPING
        # ----------------------------------------------------

        for epoch in range(1, epochs + 1):

            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=DEVICE,
                model_name=model_name
            )

            _, _, val_pr_auc = evaluate_validation(
                model=model,
                loader=val_loader,
                device=DEVICE,
                model_name=model_name
            )

            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {train_loss:.5f} | "
                f"Val PR-AUC: {val_pr_auc:.5f}"
            )

            if val_pr_auc > best_val_pr_auc:

                best_val_pr_auc = val_pr_auc
                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                patience_counter = 0

            else:

                patience_counter += 1

            if patience_counter >= patience:

                print(
                    f"Early stopping at epoch {epoch}."
                )

                break

        # ----------------------------------------------------
        # RESTORE BEST MODEL
        # ----------------------------------------------------

        if best_state is None:

            raise RuntimeError(
                "No best model state was recorded."
            )

        model.load_state_dict(best_state)

        print("Best epoch:", best_epoch)
        print("Best validation PR-AUC:", best_val_pr_auc)

        # ----------------------------------------------------
        # VALIDATION THRESHOLD SELECTION
        # ----------------------------------------------------

        y_val, p_val = predict_probabilities(
            model=model,
            loader=val_loader,
            device=DEVICE,
            model_name=model_name
        )

        threshold = choose_threshold(
            model_name,
            y_val,
            p_val
        )

        print("Selected threshold:", threshold)

        # ----------------------------------------------------
        # OUTER TEST EVALUATION
        # ----------------------------------------------------

        y_test, p_test = predict_probabilities(
            model=model,
            loader=test_loader,
            device=DEVICE,
            model_name=model_name
        )

        metrics = calculate_metrics(
            y_test,
            p_test,
            threshold
        )

        print("\nTest metrics:")

        for key, value in metrics.items():

            if key != "confusion_matrix":
                print(f"{key}: {value}")

        # ----------------------------------------------------
        # SAVE OUT-OF-FOLD PREDICTIONS
        # ----------------------------------------------------

        oof_predictions[test_idx] = p_test
        oof_fold[test_idx] = fold_number

        fold_record = {
            "model": model_name,
            "fold": fold_number,
            "seed": fold_seed,
            "train_size": len(train_idx),
            "validation_size": len(val_idx),
            "test_size": len(test_idx),
            "positive_weight": float(pos_weight.item()),
            "best_epoch": best_epoch,
            "best_validation_pr_auc": best_val_pr_auc,
            **metrics
        }

        fold_results.append(fold_record)

        # Release fold-specific objects.
        del model
        del optimizer

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # VERIFY OOF COMPLETENESS
    # --------------------------------------------------------

    if np.isnan(oof_predictions).any():

        raise RuntimeError(
            "OOF predictions contain missing values."
        )

    if np.any(oof_fold == -1):

        raise RuntimeError(
            "Some samples have no fold assignment."
        )

    if len(np.unique(oof_fold)) != 5:

        raise RuntimeError(
            "Expected exactly five OOF fold assignments."
        )

    # --------------------------------------------------------
    # SAVE FOLD RESULTS
    # --------------------------------------------------------

    fold_df = pd.DataFrame(fold_results)

    fold_path = (
        RESULTS_DIR /
        f"{model_name.lower()}_fold_metrics.csv"
    )

    fold_df.to_csv(
        fold_path,
        index=False
    )

    # --------------------------------------------------------
    # SAVE OOF PREDICTIONS
    # --------------------------------------------------------

    oof_df = pd.DataFrame({

        "sample_index": np.arange(len(graphs)),

        "actual_label": labels,

        "predicted_probability": oof_predictions,

        "fold": oof_fold

    })

    oof_path = (
        RESULTS_DIR /
        f"{model_name.lower()}_oof_predictions.csv"
    )

    oof_df.to_csv(
        oof_path,
        index=False
    )

    # --------------------------------------------------------
    # SUMMARY: MEAN AND SAMPLE STANDARD DEVIATION
    # --------------------------------------------------------

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "mcc"
    ]

    summary = {
        "model": model_name
    }

    for metric in metric_columns:

        summary[f"{metric}_mean"] = fold_df[metric].mean()

        summary[f"{metric}_std"] = fold_df[metric].std(
            ddof=1
        )

    summary_df = pd.DataFrame([summary])

    summary_path = (
        RESULTS_DIR /
        f"{model_name.lower()}_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 75)
    print(f"COMPLETED: {model_name}")
    print("=" * 75)

    print(summary_df.to_string(index=False))

    print("\nSaved:")
    print(fold_path)
    print(oof_path)
    print(summary_path)

    return fold_df, oof_df, summary_df


# ------------------------------------------------------------
# 8. MAIN EXECUTION
# ------------------------------------------------------------

def main():

    graphs, labels = load_graph_dataset()

    model_names = [
        "GraphSAGE",
        "GINE",
        "GAT"
    ]

    all_summaries = []

    for model_name in model_names:

        _, _, summary_df = run_cross_validation(
            model_name,
            graphs,
            labels
        )

        all_summaries.append(summary_df)

    final_summary = pd.concat(
        all_summaries,
        ignore_index=True
    )

    final_path = (
        RESULTS_DIR /
        "all_models_summary.csv"
    )

    final_summary.to_csv(
        final_path,
        index=False
    )

    print("\nALL MODEL EXPERIMENTS COMPLETED.")
    print(final_summary.to_string(index=False))

    print("\nFinal summary saved to:", final_path)


if __name__ == "__main__":
    main()
