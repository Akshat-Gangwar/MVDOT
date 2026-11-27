"""Run four independent feature-only KMeans baselines on CICIDS align_050."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import uuid
import warnings

import numpy as np
import scipy
import torch
from scipy.cluster.vq import kmeans2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from datasets.cicids2017 import (  # noqa: E402
    DEFAULT_CICIDS_ROOT,
    EXPERIMENT_RELATIVE_PATH,
    SAMPLE_COUNT,
    VIEW_NAMES,
    load_cicids2017_experiment,
)
from evaluation.cicids_metrics import evaluate_cluster_metrics  # noqa: E402
from evaluation.cicids_row_mapping import map_predictions_to_labels  # noqa: E402


K = 4
SEED = 20261017
N_INIT = 10
MAX_ITER = 300


def _fit_one_view(features: np.ndarray, *, seed: int) -> tuple[np.ndarray, dict]:
    """Fit one view only; initialization selection uses feature inertia only."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != SAMPLE_COUNT or not np.isfinite(x).all():
        raise ValueError("Each view must be a finite [10000, features] matrix")

    best_labels: np.ndarray | None = None
    best_inertia = float("inf")
    warning_messages: list[str] = []
    for init_index in range(N_INIT):
        rng = np.random.default_rng(seed + init_index)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            centers, labels = kmeans2(
                x,
                K,
                iter=MAX_ITER,
                minit="++",
                missing="warn",
                check_finite=False,
                rng=rng,
            )
        warning_messages.extend(str(item.message) for item in caught)
        labels = np.asarray(labels, dtype=np.int64)
        residual = x.astype(np.float64, copy=False) - centers[labels].astype(np.float64)
        inertia = float(np.einsum("ij,ij->", residual, residual))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    if best_labels is None:
        raise RuntimeError("No KMeans initialization produced predictions")
    counts = np.bincount(best_labels, minlength=K)
    return best_labels, {
        "k": K,
        "n_init": N_INIT,
        "seed": seed,
        "initialization": "k-means++",
        "max_iter": MAX_ITER,
        "selected_initialization_inertia": best_inertia,
        "cluster_counts": counts.astype(int).tolist(),
        "empty_clusters": np.flatnonzero(counts == 0).astype(int).tolist(),
        "convergence_warnings": sorted(set(warning_messages)),
    }


def _read_sample_labels(labels_path: Path, requested_rows: set[int]) -> tuple[np.ndarray, np.ndarray]:
    found: dict[int, str] = {}
    with gzip.open(labels_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"row_index", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError("CICIDS labels must contain row_index and label columns")
        for record in reader:
            row_index = int(record["row_index"])
            if row_index in requested_rows:
                if row_index in found:
                    raise ValueError(f"Duplicate label row_index: {row_index}")
                found[row_index] = record["label"]
    missing = requested_rows.difference(found)
    if missing:
        raise ValueError(f"Missing {len(missing)} CICIDS labels for requested rows")
    rows = np.asarray(sorted(found), dtype=np.int64)
    labels = np.asarray([found[int(row)] for row in rows])
    return rows, labels


def _new_output_dir() -> Path:
    root = REPO_ROOT / "experiments" / "baselines"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / f"cicids_align050_single_view_kmeans_{stamp}_{uuid.uuid4().hex[:8]}"
    destination.mkdir(parents=False, exist_ok=False)
    return destination


def run(cicids_root: Path = DEFAULT_CICIDS_ROOT) -> Path:
    # The adapter returns feature tensors and an anchor mask only. The mask is
    # deliberately unused by these single-view, unsupervised baselines.
    views, _anchor_mask = load_cicids2017_experiment(0.5, cicids_root)
    if len(views) != len(VIEW_NAMES) or any(view.shape[0] != SAMPLE_COUNT for view in views):
        raise ValueError("align_050 loader returned unexpected view counts or row counts")

    # Complete all four feature-only fits before opening any label or mapping file.
    positional_predictions: dict[str, np.ndarray] = {}
    fit_details: dict[str, dict] = {}
    for index, (name, tensor) in enumerate(zip(VIEW_NAMES, views)):
        prediction, details = _fit_one_view(tensor.numpy(), seed=SEED + index * N_INIT)
        positional_predictions[name] = prediction
        fit_details[name] = details

    # Evaluation-only phase: map each positional result through that view's own
    # observed_order, then join canonical retained-row labels.
    manifest_path = (
        cicids_root / EXPERIMENT_RELATIVE_PATH / "align_050" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    label_path = cicids_root / "outputs" / "labels.csv.gz"
    mapped: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    label_rows_all: set[int] = set()
    for name in VIEW_NAMES:
        order = np.asarray(manifest["views"][name]["observed_order"], dtype=np.int64)
        if order.shape != (SAMPLE_COUNT,):
            raise ValueError(f"{name}.observed_order has unexpected shape {order.shape}")
        mapped[name] = (order, positional_predictions[name])
        label_rows_all.update(map(int, order))
    label_rows, label_values = _read_sample_labels(label_path, label_rows_all)

    metrics: dict[str, dict] = {}
    row_mapped_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in VIEW_NAMES:
        order, prediction = mapped[name]
        row_ids, true_labels, ordered_prediction = map_predictions_to_labels(
            prediction, order, label_rows, label_values
        )
        metrics[name] = evaluate_cluster_metrics(true_labels.astype(str), ordered_prediction)
        row_mapped_predictions[name] = (row_ids, ordered_prediction)

    destination = _new_output_dir()
    for name in VIEW_NAMES:
        np.save(destination / f"{name}_predictions_by_view_position.npy", positional_predictions[name])
        row_ids, prediction = row_mapped_predictions[name]
        with (destination / f"{name}_predictions_by_row_index.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(("row_index", "cluster"))
            writer.writerows(zip(row_ids.tolist(), prediction.tolist()))
        metrics[name]["predicted_cluster_distribution"] = {
            str(cluster): int(count)
            for cluster, count in zip(*np.unique(prediction, return_counts=True))
        }

    metadata = {
        "baseline": "four isolated single-view KMeans fits",
        "source_alignment_rate": 0.5,
        "source_manifest": str(manifest_path.resolve()),
        "selected_rows": SAMPLE_COUNT,
        "views": list(VIEW_NAMES),
        "feature_shapes": {name: list(view.shape) for name, view in zip(VIEW_NAMES, views)},
        "configuration": {
            "k": K,
            "seed": SEED,
            "n_init": N_INIT,
            "seed_per_view": {name: SEED + i * N_INIT for i, name in enumerate(VIEW_NAMES)},
            "initialization": "k-means++",
            "max_iter": MAX_ITER,
            "implementation": "scipy.cluster.vq.kmeans2",
            "empty_cluster_policy": "warn and retain previous center",
            "best_initialization_selection": "minimum feature-only squared Euclidean inertia",
        },
        "fit_details": fit_details,
        "evaluation_metrics": metrics,
        "evaluation_protocol": "CICIDS Hungarian ACC and scikit-learn NMI/ARI when available; evaluation after all fits",
        "training_used_labels": False,
        "training_used_canonical_row_mappings": False,
        "row_mapping": "each prediction position -> that view's observed_order -> labels.csv.gz row_index; evaluation only",
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
    }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cicids-root", type=Path, default=DEFAULT_CICIDS_ROOT)
    args = parser.parse_args()
    print(run(args.cicids_root))


if __name__ == "__main__":
    main()
