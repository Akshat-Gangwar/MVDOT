import inspect
import importlib.util

import numpy as np
import pytest

from datasets.cicids2017 import load_cicids2017_experiment
from evaluation.cicids_metrics import clustering_accuracy, evaluate_cluster_metrics
from evaluation.cicids_row_mapping import map_predictions_to_labels
from evaluation.four_view_inference import predict_four_view
from matching.four_view_matching import four_view_matching_loss
from scripts.run_cicids_four_view_smoke import run


def test_reference_view_observed_order_maps_predictions_to_retained_row_labels():
    # Common anchors remain at the same positions; each unaligned view has its
    # own deranged order. Predictions are in the reference view's row order.
    sample_ids = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int64)
    anchor_mask = np.array([True, False, True, False, False, True, False, True])
    observed_orders = [
        np.array([10, 40, 30, 50, 70, 60, 20, 80]),
        np.array([10, 50, 30, 70, 20, 60, 40, 80]),
        np.array([10, 70, 30, 20, 40, 60, 50, 80]),
        np.array([10, 40, 30, 70, 20, 60, 50, 80]),
    ]
    for order in observed_orders:
        assert np.array_equal(order[anchor_mask], sample_ids[anchor_mask])
        assert sorted(order[~anchor_mask]) == sorted(sample_ids[~anchor_mask])

    reference_view = 2
    reference_order = observed_orders[reference_view]
    labels_by_row = {row_id: f"class_{row_id % 3}" for row_id in sample_ids}
    label_rows = np.array([70, 20, 80, 10, 50, 40, 60, 30], dtype=np.int64)
    label_values = np.array([labels_by_row[row_id] for row_id in label_rows])
    positional_predictions = np.array([0, 1, 2, 0, 1, 2, 0, 1])

    row_ids, aligned_labels, aligned_predictions = map_predictions_to_labels(
        positional_predictions, reference_order, label_rows, label_values
    )
    assert np.array_equal(row_ids, reference_order)
    assert aligned_labels.tolist() == [labels_by_row[i] for i in reference_order]
    assert np.array_equal(aligned_predictions, positional_predictions)
    assert not np.array_equal(row_ids, sample_ids)  # shuffled reference order is respected


def test_cluster_accuracy_is_invariant_to_cluster_id_permutation():
    labels = np.array(["BENIGN", "BENIGN", "DDoS", "DDoS", "PortScan", "PortScan"])
    clusters = np.array([0, 0, 1, 1, 2, 2])
    permuted = np.array([17, 17, 4, 4, 99, 99])
    assert clustering_accuracy(labels, clusters) == 1.0
    assert clustering_accuracy(labels, permuted) == 1.0
    assert clustering_accuracy(labels, clusters) == clustering_accuracy(labels, permuted)


def test_evaluation_uses_sklearn_nmi_ari_when_available_without_substitution():
    labels = np.array(["BENIGN", "BENIGN", "DDoS", "DDoS", "PortScan", "PortScan"])
    clusters = np.array([2, 2, 0, 0, 1, 1])
    metrics = evaluate_cluster_metrics(labels, clusters)
    if importlib.util.find_spec("sklearn") is None:
        assert metrics["NMI"] is None and metrics["ARI"] is None
        assert len(metrics["unverified_metrics"]) == 2
    else:
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

        assert metrics["NMI"] == normalized_mutual_info_score(labels, clusters)
        assert metrics["ARI"] == adjusted_rand_score(labels, clusters)


def test_mapping_rejects_duplicate_or_missing_label_row_indices():
    with pytest.raises(ValueError, match="must be unique"):
        map_predictions_to_labels(
            np.array([0, 1]), np.array([2, 3]), np.array([2, 2]), np.array(["a", "b"])
        )
    with pytest.raises(ValueError, match="No label rows"):
        map_predictions_to_labels(
            np.array([0, 1]), np.array([2, 3]), np.array([2]), np.array(["a"])
        )


def test_label_inputs_remain_outside_training_matching_and_inference_signatures():
    for api in (run, four_view_matching_loss, predict_four_view, load_cicids2017_experiment):
        names = [name.lower() for name in inspect.signature(api).parameters]
        assert not any(
            token in name
            for name in names
            for token in ("label", "ground_truth", "sample_id", "row_mapping")
        )
    assert "map_predictions_to_labels" not in run.__code__.co_names
    assert "evaluate_cluster_metrics" not in run.__code__.co_names
    assert "map_predictions_to_labels" not in four_view_matching_loss.__code__.co_names
    assert "map_predictions_to_labels" not in predict_four_view.__code__.co_names

