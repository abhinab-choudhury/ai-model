"""Evaluation helpers. Note: RMSE (paper Table 9) is not used for hard
classification; macro-F1 + per-class scores + confusion matrix are reported."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_offensive": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_offensive": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_offensive": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
    }


def rmse_proba(y_true, proba) -> float:
    """RMSE on predicted *probabilities* (sqrt of Brier score). The paper's
    RMSE is undefined; for hard 0/1 predictions RMSE is identically
    sqrt(1-accuracy), which contradicts the paper's own tables (see
    RESULTS_COMPARISON.md). Probability RMSE is the honest, defined version."""
    y = np.asarray(y_true, dtype=float); p = np.asarray(proba, dtype=float)
    return round(float(np.sqrt(np.mean((p - y) ** 2))), 4)


def save_confusion_matrix(y_true, y_pred, path: str, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Not offensive", "Offensive"])
    ax.set_yticks([0, 1], ["Not offensive", "Offensive"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title or "Confusion matrix")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
