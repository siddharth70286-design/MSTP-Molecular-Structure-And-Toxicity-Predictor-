
# ============================================================
# MSTP V3 NR-AR — EVALUATION MODULE
# File: reproduction/evaluation.py
# ============================================================

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix
)


# ------------------------------------------------------------
# 1. CALCULATE CLASSIFICATION METRICS
# ------------------------------------------------------------

def calculate_metrics(y_true, y_prob, threshold=0.5):

    """
    Calculate classification metrics using a specified
    probability threshold.

    Parameters
    ----------
    y_true : array-like
        Actual binary labels.

    y_prob : array-like
        Predicted probabilities.

    threshold : float
        Probability threshold for classification.

    Returns
    -------
    dict
        Classification metrics and confusion matrix.
    """

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    if len(y_true) != len(y_prob):
        raise ValueError(
            "Actual labels and predicted probabilities "
            "must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if not np.isfinite(y_prob).all():
        raise ValueError(
            "Predicted probabilities contain invalid values."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must be binary: 0 or 1.")

    if not np.isin(np.unique(y_true), [0, 1]).all():
        raise ValueError("Unexpected label values.")

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "ROC-AUC requires both positive and negative labels."
        )

    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError(
            "Predicted probabilities must lie between 0 and 1."
        )

    # Convert probabilities into binary predictions.
    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix:
    # [[TN, FP],
    #  [FN, TP]]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true, y_prob
        ),

        "pr_auc": average_precision_score(
            y_true, y_prob
        ),

        "mcc": matthews_corrcoef(
            y_true, y_pred
        ),

        "threshold": threshold,

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "confusion_matrix": cm.tolist()
    }

    return metrics


# ------------------------------------------------------------
# 2. GRAPH SAGE / GAT THRESHOLD SELECTION
# ------------------------------------------------------------

def find_best_threshold(y_true, y_prob):

    """
    Select the threshold that maximizes validation F1.

    Original threshold range:
    0.05 to 0.95, with increments of 0.01.

    Used by GraphSAGE and GAT.
    """

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    thresholds = np.round(
        np.arange(0.05, 0.951, 0.01),
        2
    )

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:

        y_pred = (
            y_prob >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        if current_f1 > best_f1:

            best_f1 = current_f1
            best_threshold = threshold

    return float(best_threshold)


# ------------------------------------------------------------
# 3. GINE THRESHOLD SELECTION
# ------------------------------------------------------------

def select_threshold(y_true, y_prob):

    """
    GINE-specific threshold selection.

    Original threshold range:
    0.05 to 0.99, with increments of 0.01.

    This is intentionally separate from the
    GraphSAGE / GAT threshold function.
    """

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    thresholds = np.round(
        np.arange(0.05, 0.991, 0.01),
        2
    )

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:

        y_pred = (
            y_prob >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        if current_f1 > best_f1:

            best_f1 = current_f1
            best_threshold = threshold

    return float(best_threshold)


# ------------------------------------------------------------
# 4. QUICK MODULE TEST
# ------------------------------------------------------------

if __name__ == "__main__":

    actual = np.array([
        0, 0, 0, 1, 1, 1
    ])

    predicted = np.array([
        0.10, 0.20, 0.30,
        0.70, 0.80, 0.90
    ])

    threshold = find_best_threshold(
        actual,
        predicted
    )

    results = calculate_metrics(
        actual,
        predicted,
        threshold
    )

    print("\nEVALUATION MODULE TEST")
    print("-" * 45)

    for name, value in results.items():

        print(f"{name}: {value}")

    print("\n[PASS] Evaluation module test completed.")
