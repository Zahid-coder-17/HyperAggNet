"""Classification evaluation metrics for peptide-level amyloid prediction (AP task).

Includes Accuracy, Precision, Recall/Sensitivity, Specificity, F1, MCC, ROC-AUC, PR-AUC,
Brier Score, and Expected Calibration Error (ECE).
"""

from typing import Dict, List, Union, Tuple, Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    precision_recall_curve,
    brier_score_loss,
    auc,
    confusion_matrix,
)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Computes Expected Calibration Error (ECE) for probability calibration."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper) if i > 0 else (y_prob >= bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_classification_metrics(
    targets: Union[List[float], np.ndarray],
    probabilities: Union[List[float], np.ndarray],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Computes comprehensive binary classification metrics.

    Returns:
        Dict with accuracy, precision, recall (sensitivity), specificity, f1, mcc,
        roc_auc, pr_auc, brier_score, ece, confusion_matrix.
    """
    y_true = np.array(targets, dtype=np.int32)
    y_prob = np.array(probabilities, dtype=np.float32)

    if len(y_true) == 0:
        return {}

    y_pred = (y_prob >= threshold).astype(np.int32)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    # Confusion matrix & Specificity
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # ROC-AUC & PR-AUC
    try:
        if len(np.unique(y_true)) > 1:
            roc_auc = float(roc_auc_score(y_true, y_prob))
            prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = float(auc(rec_arr, prec_arr))
        else:
            roc_auc = 0.5
            pr_auc = 0.0
    except Exception:
        roc_auc = 0.5
        pr_auc = 0.0

    # Probability calibration metrics
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_expected_calibration_error(y_true, y_prob, n_bins=10)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "sensitivity": rec,
        "specificity": spec,
        "f1": f1,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "ece": ece,
        "confusion_matrix": [int(tn), int(fp), int(fn), int(tp)],
    }
