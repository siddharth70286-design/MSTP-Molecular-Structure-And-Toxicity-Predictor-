
# ============================================================
# MSTP V3 NR-AR — TRAINING AND VALIDATION UTILITIES
# File: reproduction/training.py
# ============================================================

import numpy as np
import torch

from sklearn.metrics import average_precision_score


# ------------------------------------------------------------
# 1. MODEL FORWARD-PASS HANDLER
# ------------------------------------------------------------

def model_forward(model, batch, model_name):

    """
    Routes graph batches through the correct model architecture.

    GINE requires edge_attr.
    GraphSAGE and GAT do not consume edge_attr.
    """

    if model_name.upper() == "GINE":

        return model(
            batch.x,
            batch.edge_index,
            batch.batch,
            batch.edge_attr
        )

    elif model_name.upper() in ["GRAPHSAGE", "GAT"]:

        return model(
            batch.x,
            batch.edge_index,
            batch.batch
        )

    else:

        raise ValueError(
            f"Unknown model architecture: {model_name}"
        )


# ------------------------------------------------------------
# 2. TRAIN FOR ONE EPOCH
# ------------------------------------------------------------

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    model_name
):

    """
    Performs one complete training epoch.

    GAT additionally uses gradient clipping
    with max_norm=5.0.
    """

    model.train()

    total_loss = 0.0
    total_graphs = 0

    for batch in loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        logits = model_forward(
            model,
            batch,
            model_name
        )

        labels = batch.y.view(-1).float()

        loss = criterion(
            logits.view(-1),
            labels
        )

        loss.backward()

        # Original GAT training procedure:
        # gradient clipping with maximum norm 5.0.
        if model_name.upper() == "GAT":

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

        optimizer.step()

        number_of_graphs = labels.numel()

        total_loss += (
            loss.item() * number_of_graphs
        )

        total_graphs += number_of_graphs

    if total_graphs == 0:
        raise ValueError("Training loader is empty.")

    return total_loss / total_graphs


# ------------------------------------------------------------
# 3. GENERATE PREDICTIONS
# ------------------------------------------------------------

@torch.no_grad()
def predict_probabilities(
    model,
    loader,
    device,
    model_name
):

    """
    Generates sigmoid probabilities for all graphs
    in a DataLoader.

    Returns:
        y_true: actual labels
        y_prob: predicted probabilities
    """

    model.eval()

    all_labels = []
    all_probabilities = []

    for batch in loader:

        batch = batch.to(device)

        logits = model_forward(
            model,
            batch,
            model_name
        )

        probabilities = torch.sigmoid(
            logits.view(-1)
        )

        labels = batch.y.view(-1)

        all_labels.extend(
            labels.detach().cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities.detach().cpu().numpy().tolist()
        )

    y_true = np.asarray(
        all_labels,
        dtype=int
    )

    y_prob = np.asarray(
        all_probabilities,
        dtype=float
    )

    if len(y_true) == 0:
        raise ValueError("Prediction loader is empty.")

    if len(y_true) != len(y_prob):
        raise RuntimeError(
            "Prediction and label counts do not match."
        )

    return y_true, y_prob


# ------------------------------------------------------------
# 4. VALIDATION PR-AUC
# ------------------------------------------------------------

def evaluate_validation(
    model,
    loader,
    device,
    model_name
):

    """
    Evaluates a model on validation data.

    Returns validation labels, probabilities
    and average precision (PR-AUC).
    """

    y_true, y_prob = predict_probabilities(
        model,
        loader,
        device,
        model_name
    )

    if len(np.unique(y_true)) < 2:

        raise ValueError(
            "Validation data must contain both classes "
            "to calculate PR-AUC."
        )

    validation_pr_auc = average_precision_score(
        y_true,
        y_prob
    )

    return (
        y_true,
        y_prob,
        float(validation_pr_auc)
    )


# ------------------------------------------------------------
# 5. QUICK IMPORT TEST
# ------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MSTP V3 NR-AR TRAINING MODULE")
    print("=" * 60)

    print("Available functions:")

    print("1. model_forward()")
    print("2. train_one_epoch()")
    print("3. predict_probabilities()")
    print("4. evaluate_validation()")

    print("\nArchitecture-specific handling:")

    print("- GraphSAGE: node features and connectivity")
    print("- GINE: node features, connectivity and edge features")
    print("- GAT: node features, connectivity and gradient clipping")

    print("\n[PASS] Training utilities are defined.")
