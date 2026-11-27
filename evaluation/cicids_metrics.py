"""Evaluation-only CICIDS clustering metric helpers.

The Hungarian ACC below mirrors ``CICIDS/src/evaluate.py``. NMI and ARI are
called from scikit-learn exactly as in ``CICIDS/src/evaluate.py`` when the
dependency is available. If it is unavailable, they are explicitly returned
as unverified rather than substituted with unvalidated implementations.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def clustering_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Return Hungarian-matched clustering accuracy, matching CICIDS evaluate.py."""
    true = np.asarray(labels)
    predicted = np.asarray(predictions)
    if true.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Labels and predictions must be vectors")
    if len(true) != len(predicted):
        raise ValueError("Labels and predictions must have the same number of rows")
    if not len(true):
        raise ValueError("Cannot evaluate an empty set of predictions")

    _, true_codes = np.unique(true, return_inverse=True)
    _, predicted_codes = np.unique(predicted, return_inverse=True)
    size = max(int(true_codes.max()) + 1, int(predicted_codes.max()) + 1)
    contingency = np.zeros((size, size), dtype=np.int64)
    np.add.at(contingency, (true_codes, predicted_codes), 1)
    rows, columns = linear_sum_assignment(contingency.max() - contingency)
    return float(contingency[rows, columns].sum() / len(true))


def evaluate_cluster_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """Evaluate ACC plus CICIDS' scikit-learn NMI/ARI when installed."""
    true = np.asarray(labels)
    predicted = np.asarray(predictions)
    if true.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Labels and predictions must be vectors")
    if len(true) != len(predicted):
        raise ValueError("Labels and predictions must have the same number of rows")
    if not len(true):
        raise ValueError("Cannot evaluate an empty set of predictions")

    result = {
        "ACC": clustering_accuracy(true, predicted),
        "NMI": None,
        "ARI": None,
        "unverified_metrics": [],
    }
    try:
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    except ModuleNotFoundError:
        result["unverified_metrics"] = [
            "NMI: scikit-learn is unavailable; no fallback was used",
            "ARI: scikit-learn is unavailable; no fallback was used",
        ]
    else:
        result["NMI"] = float(normalized_mutual_info_score(true, predicted))
        result["ARI"] = float(adjusted_rand_score(true, predicted))
    return result


__all__ = ("clustering_accuracy", "evaluate_cluster_metrics")
