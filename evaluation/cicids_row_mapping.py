"""Post-training mapping from CICIDS predictions to retained-row labels.

This module is deliberately separate from the training, matching, and
inference APIs. CICIDS predictions are indexed in the selected reference
view's observed order; the returned row indices are the canonical
``labels.csv.gz`` ``row_index`` values.
"""

from __future__ import annotations

import numpy as np


def map_predictions_to_labels(
    predictions: np.ndarray,
    reference_observed_order: np.ndarray,
    label_row_indices: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical row IDs, matching labels, and predictions in run order.

    Call only after fitting and inference have completed. ``reference_observed_order``
    is the ``observed_order`` array for the reference view selected by
    four-view inference. The label table is indexed by its explicit
    ``row_index`` column rather than assumed to be in the same row order.
    """
    predicted = np.asarray(predictions)
    observed = np.asarray(reference_observed_order)
    label_rows = np.asarray(label_row_indices)
    label_values = np.asarray(labels)

    if predicted.ndim != 1 or observed.ndim != 1:
        raise ValueError("predictions and reference_observed_order must be vectors")
    if len(predicted) != len(observed):
        raise ValueError("predictions and reference_observed_order must have equal length")
    if label_rows.ndim != 1 or label_values.ndim != 1 or len(label_rows) != len(label_values):
        raise ValueError("label_row_indices and labels must be equal-length vectors")
    if observed.dtype.kind not in "iu" or label_rows.dtype.kind not in "iu":
        raise ValueError("Observed and label row indices must be integers")
    if len(np.unique(observed)) != len(observed):
        raise ValueError("reference_observed_order must contain unique canonical row indices")
    if len(np.unique(label_rows)) != len(label_rows):
        raise ValueError("label_row_indices must be unique")
    if len(observed) == 0:
        raise ValueError("Cannot map an empty prediction vector")

    sort_order = np.argsort(label_rows)
    sorted_rows = label_rows[sort_order]
    locations = np.searchsorted(sorted_rows, observed)
    in_bounds = locations < len(sorted_rows)
    found = np.zeros(len(observed), dtype=bool)
    found[in_bounds] = sorted_rows[locations[in_bounds]] == observed[in_bounds]
    if not found.all():
        missing = observed[~found][:5].tolist()
        raise ValueError(f"No label rows found for canonical row indices: {missing}")
    aligned_labels = label_values[sort_order[locations]]
    return observed.astype(np.int64, copy=False), aligned_labels, predicted.copy()


__all__ = ("map_predictions_to_labels",)
