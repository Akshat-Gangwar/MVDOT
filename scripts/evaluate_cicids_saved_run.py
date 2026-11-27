"""Post-training evaluation for a saved CICIDS four-view smoke run."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.cicids2017 import EXPERIMENT_RELATIVE_PATH
from evaluation.cicids_metrics import evaluate_cluster_metrics
from evaluation.cicids_row_mapping import map_predictions_to_labels


REPO_ROOT = Path(__file__).resolve().parents[1]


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
    row_indices = np.asarray(sorted(found), dtype=np.int64)
    labels = np.asarray([found[int(index)] for index in row_indices])
    return row_indices, labels


def _new_output_dir(requested: Path | None) -> Path:
    root = REPO_ROOT / "experiments"
    root.mkdir(parents=True, exist_ok=True)
    if requested is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        requested = root / f"cicids4_eval_{stamp}_{uuid.uuid4().hex[:8]}"
    requested = requested.resolve()
    if requested == root.resolve() or root.resolve() not in requested.parents:
        raise ValueError(f"Evaluation output must be a new directory under {root}")
    requested.mkdir(parents=True, exist_ok=False)
    return requested


def evaluate_saved_run(
    run_dir: Path,
    cicids_root: Path,
    output_dir: Path | None = None,
) -> Path:
    run_dir = run_dir.resolve()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    run_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    predictions = np.load(run_dir / "predictions.npy", allow_pickle=False)
    if predictions.ndim != 1 or len(predictions) != int(metadata["selected_rows"]):
        raise ValueError("Saved predictions do not match the run's selected row count")
    if not np.isfinite(predictions).all():
        raise ValueError("Saved predictions contain non-finite values")

    rate = float(metadata["source_alignment_rate"])
    rate_tag = f"align_{int(round(rate * 100)):03d}"
    manifest_path = cicids_root / EXPERIMENT_RELATIVE_PATH / rate_tag / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    view_records = manifest["views"]
    reference_index = int(run_metrics["reference_view_index"])
    view_names = list(view_records)
    if reference_index < 0 or reference_index >= len(view_names):
        raise ValueError("Saved reference view index is outside the manifest view list")
    reference_name = view_names[reference_index]
    reference_order = np.asarray(
        view_records[reference_name]["observed_order"], dtype=np.int64
    )
    if len(reference_order) != len(predictions):
        raise ValueError("Reference observed_order length differs from saved predictions")

    requested_rows = set(map(int, reference_order))
    label_rows, label_values = _read_sample_labels(
        cicids_root / "outputs" / "labels.csv.gz", requested_rows
    )
    row_ids, true_labels, mapped_predictions = map_predictions_to_labels(
        predictions, reference_order, label_rows, label_values
    )
    result = evaluate_cluster_metrics(true_labels.astype(str), mapped_predictions)
    classes, class_counts = np.unique(true_labels.astype(str), return_counts=True)
    clusters, cluster_counts = np.unique(mapped_predictions, return_counts=True)
    result.update({
        "samples": int(len(mapped_predictions)),
        "ground_truth_class_count": int(len(classes)),
        "ground_truth_class_distribution": {
            str(label): int(count) for label, count in zip(classes, class_counts)
        },
        "predicted_cluster_distribution": {
            str(cluster.item() if hasattr(cluster, "item") else cluster): int(count)
            for cluster, count in zip(clusters, cluster_counts)
        },
        "sample_scope": "10,000-row seeded sample from the deduplicated retained CICIDS rows; not full-dataset performance",
        "reference_view_index": reference_index,
        "reference_view_name": reference_name,
        "label_source": str((cicids_root / "outputs" / "labels.csv.gz").resolve()),
        "row_mapping": "prediction position -> selected reference view observed_order -> labels.csv.gz row_index",
        "training_or_matching_used_labels": False,
        "training_or_matching_used_hidden_row_mappings": False,
    })

    destination = _new_output_dir(output_dir)
    with (destination / "predictions_with_row_ids.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_index", "cluster"))
        writer.writerows(zip(row_ids.tolist(), mapped_predictions.tolist()))
    (destination / "evaluation.json").write_text(
        json.dumps({
            "saved_run_dir": str(run_dir),
            "source_alignment_manifest": str(manifest_path.resolve()),
            "selected_rows": len(row_ids),
            "metrics": result,
        }, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cicids-root", type=Path, default=Path(
        r"C:\Users\aksha\OneDrive\Documents\CICIDS"
    ))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    print(evaluate_saved_run(args.run_dir, args.cicids_root, args.output_dir))


if __name__ == "__main__":
    main()
