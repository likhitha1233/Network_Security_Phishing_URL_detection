import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

POSITIVE_LABEL = 1
METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "roc_auc")


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def bootstrap_confidence_intervals(
    y_true,
    y_pred,
    y_proba,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Percentile bootstrap over test rows for each metric."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    n_rows = len(y_true)
    samples = {name: [] for name in METRIC_NAMES}
    for _ in range(n_resamples):
        indices = rng.integers(0, n_rows, size=n_rows)
        try:
            resample_metrics = compute_metrics(
                y_true[indices], y_pred[indices], y_proba[indices]
            )
        except ValueError:
            # A resample with only one class has no defined ROC-AUC.
            continue
        for name in METRIC_NAMES:
            samples[name].append(resample_metrics[name])
    alpha = (1.0 - confidence) / 2.0
    intervals = {}
    for name in METRIC_NAMES:
        values = samples[name]
        intervals[name] = {
            "ci_low": float(np.percentile(values, 100 * alpha)) if values else None,
            "ci_high": float(np.percentile(values, 100 * (1 - alpha))) if values else None,
            "valid_resamples": len(values),
        }
    return intervals
