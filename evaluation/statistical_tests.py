"""Statistical significance testing and bootstrap confidence intervals."""

from typing import Dict, List, Tuple, Any
import numpy as np
from scipy.stats import wilcoxon
from sklearn.utils import resample
from sklearn.metrics import matthews_corrcoef, accuracy_score, f1_score


def compute_bootstrap_ci(
    y_true: List[int],
    y_prob: List[float],
    metric_func: Any = matthews_corrcoef,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> Tuple[float, float, float]:
    """Computes bootstrap estimate and (lower, upper) confidence interval."""
    rng = np.random.RandomState(random_seed)
    y_true_arr = np.array(y_true)
    y_prob_arr = np.array(y_prob)
    y_pred_arr = (y_prob_arr >= 0.5).astype(np.int32)

    point_estimate = float(metric_func(y_true_arr, y_pred_arr))
    boot_scores = []

    for _ in range(n_bootstraps):
        indices = rng.choice(len(y_true_arr), size=len(y_true_arr), replace=True)
        sample_true = y_true_arr[indices]
        sample_pred = y_pred_arr[indices]

        # Avoid zero variance in bootstrap samples
        if len(np.unique(sample_true)) > 1 and len(np.unique(sample_pred)) > 1:
            boot_scores.append(metric_func(sample_true, sample_pred))

    if not boot_scores:
        return point_estimate, point_estimate, point_estimate

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_scores, alpha * 100))
    upper = float(np.percentile(boot_scores, (1.0 - alpha) * 100))
    return point_estimate, lower, upper


def paired_significance_test(
    scores_model_a: List[float],
    scores_model_b: List[float],
) -> Dict[str, Any]:
    """Runs a paired Wilcoxon signed-rank test between two models across seeds/splits."""
    diffs = np.array(scores_model_a) - np.array(scores_model_b)
    if np.all(diffs == 0):
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}

    try:
        stat, p_val = wilcoxon(scores_model_a, scores_model_b)
        return {
            "statistic": float(stat),
            "p_value": float(p_val),
            "significant": bool(p_val < 0.05),
        }
    except Exception:
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}
