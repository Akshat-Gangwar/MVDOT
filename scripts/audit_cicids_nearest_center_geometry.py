"""Read-only nearest-center geometry audit for saved CICIDS four-view checkpoints."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.cicids2017 import load_cicids2017_experiment  # noqa: E402
from evaluation.four_view_inference import predict_four_view  # noqa: E402
from models.four_view_mvdot import FourViewMvDOT  # noqa: E402
from scripts.run_cicids_four_view_smoke import _select_mask_balanced_rows  # noqa: E402

RUNS = {
    "control": ROOT / "experiments" / "cicids4_diagnostic_20261017T175415522511Z_135ddbb3",
    "warmup": ROOT / "experiments" / "cicids4_warmup_ablation_20261017T175601502805Z_d5f13626",
}
ATOL = RTOL = 1e-6


def _quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    q = np.quantile(values, [0, .05, .5, .95, 1])
    return dict(zip(("min", "p05", "median", "p95", "max"), map(float, q)))


def _scalar_stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(values.min()), "p05": float(np.quantile(values, .05)),
        "median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
        "max": float(values.max()), "mean": float(values.mean()),
        "std_population": float(values.std(ddof=0)),
    }


def _geometry(fused: np.ndarray, centers: np.ndarray, mask: np.ndarray, predictions: np.ndarray) -> dict:
    distances = np.linalg.norm(fused[:, None, :] - centers[None, :, :], axis=2)
    nearest = distances.min(axis=1)
    order = np.argsort(distances, axis=1, kind="stable")
    margins = np.sort(distances, axis=1, kind="stable")[:, 1] - nearest
    nearest_labels = distances.argmin(axis=1)
    if not np.array_equal(nearest_labels, predictions):
        raise RuntimeError("Recomputed nearest-center labels disagree with inference predictions")

    splits = {}
    for split_name, selected in (("all", np.ones(len(mask), dtype=bool)), ("anchors", mask), ("unaligned", ~mask)):
        ds = distances[selected]
        split_nearest = nearest[selected]
        split_order = order[selected]
        split_delta = ds - split_nearest[:, None]
        split_predictions = nearest_labels[selected]
        per_center = []
        rank_names = ("nearest", "second_nearest", "third_nearest", "farthest")
        for center_index in range(centers.shape[0]):
            delta = split_delta[:, center_index]
            per_center.append({
                "center_index": center_index,
                "distance": _scalar_stats(ds[:, center_index]),
                "rank_fraction": {
                    rank_names[rank]: float((split_order[:, rank] == center_index).mean())
                    for rank in range(centers.shape[0])
                },
                "distance_minus_nearest": _scalar_stats(delta),
            })
        by_winner = {
            str(i): _scalar_stats(split_nearest[split_predictions == i])
            for i in range(centers.shape[0]) if np.any(split_predictions == i)
        }
        counts = np.bincount(split_predictions, minlength=centers.shape[0]).astype(int).tolist()
        splits[split_name] = {
            "sample_count": int(selected.sum()),
            "nearest_center_counts": counts,
            "nearest_distance": _scalar_stats(split_nearest),
            "nearest_second_margin": _scalar_stats(margins[selected]),
            "nearest_distance_by_winning_center": by_winner,
            "per_center": per_center,
        }

    center_centroid = centers.mean(axis=0)
    centered = fused - center_centroid
    center_norms = np.linalg.norm(centers, axis=1)
    normalized_centers = F.normalize(torch.from_numpy(centers), dim=1).numpy()
    center_cosines = normalized_centers @ normalized_centers.T
    center_distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    return {
        "center_norms": center_norms.tolist(),
        "center_pairwise_euclidean_distances": center_distances.tolist(),
        "center_pairwise_cosine_similarities": center_cosines.tolist(),
        "embedding": {
            "shape": list(fused.shape),
            "mean_by_dimension": fused.mean(axis=0).tolist(),
            "variance_by_dimension_population": fused.var(axis=0, ddof=0).tolist(),
            "norm": _scalar_stats(np.linalg.norm(fused, axis=1)),
        },
        "relative_to_center_centroid": {
            "centroid": center_centroid.tolist(),
            "centroid_norm": float(np.linalg.norm(center_centroid)),
            "offset_mean_by_dimension": centered.mean(axis=0).tolist(),
            "offset_variance_by_dimension_population": centered.var(axis=0, ddof=0).tolist(),
            "distance_to_centroid": _scalar_stats(np.linalg.norm(centered, axis=1)),
        },
        "splits": splits,
    }


def run() -> Path:
    metadata = {name: json.loads((path / "metadata.json").read_text(encoding="utf-8")) for name, path in RUNS.items()}
    control_config = metadata["control"]["config"]
    if any(meta["config"] != control_config for meta in metadata.values()):
        raise ValueError("Control and warmup artifacts do not share the same base config")
    if not all(meta.get("labels_loaded") is False and meta.get("canonical_row_mappings_loaded", False) is False for meta in metadata.values()):
        raise RuntimeError("Run metadata does not confirm label and canonical mapping isolation")

    alignment_rate = float(control_config["alignment_rate"])
    all_views, all_mask = load_cicids2017_experiment(alignment_rate, Path(metadata["control"]["cicids_root"]))
    selected = _select_mask_balanced_rows(
        all_mask, int(control_config["subset_size"]), int(control_config["aligned_subset_count"])
    )
    views = [view.index_select(0, selected) for view in all_views]
    mask = all_mask.index_select(0, selected).cpu().numpy().astype(bool)
    del all_views, all_mask

    reports = {}
    saved_stage_info = {}
    for name, run_dir in RUNS.items():
        diagnostic = json.loads((run_dir / "diagnostics.json").read_text(encoding="utf-8"))
        if name == "control":
            snapshots = diagnostic["snapshots"]
            initialization_name = snapshots[0]["snapshot"]
            final_name = snapshots[-1]["snapshot"]
        else:
            snapshots = diagnostic["snapshots"]
            initialization_name = next(
                item["snapshot"] for item in snapshots
                if item["snapshot"] == "after_post_warmup_barycenter_initialization"
            )
            final_name = snapshots[-1]["snapshot"]
        checkpoint_path = run_dir / "checkpoint.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if set(checkpoint) != {"model_state_dict"}:
            raise ValueError(f"Unexpected checkpoint format in {checkpoint_path}")
        model_config = control_config["model"]
        model = FourViewMvDOT(
            input_dims=model_config["input_dims"],
            num_clusters=int(model_config["num_clusters"]),
            latent_dim=int(model_config["latent_dim"]),
            hidden_dims=tuple(model_config["hidden_dims"]),
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        training = dict(control_config["training"])
        inference = predict_four_view(
            model, views, torch.from_numpy(mask),
            transport_epsilon=float(training["transport_epsilon"]),
            transport_iterations=int(training["transport_iterations"]),
            matching_epsilon=float(training["matching_epsilon"]),
            matching_iterations=int(training["matching_iterations"]),
            marginal_tolerance=float(training["matching_marginal_tolerance"]),
            graph_neighbors=int(training["matching_neighbors"]),
            chunk_size=int(training["matching_chunk_size"]),
            fallback_seed=int(control_config["seed"]),
        )
        recomputed_fused = inference.fused_embeddings.cpu().numpy()
        recomputed_predictions = inference.predictions.cpu().numpy().astype(np.int64)
        saved_fused = np.load(run_dir / "fused_embeddings.npy", allow_pickle=False)
        saved_predictions = np.load(run_dir / "predictions.npy", allow_pickle=False)
        if not np.isfinite(recomputed_fused).all() or not np.isfinite(recomputed_predictions).all():
            raise RuntimeError(f"Non-finite inference output for {name}")
        embedding_delta = float(np.max(np.abs(recomputed_fused - saved_fused)))
        prediction_mismatches = int(np.count_nonzero(recomputed_predictions != saved_predictions))
        geometry = _geometry(recomputed_fused, model.centers.detach().cpu().numpy(), mask, recomputed_predictions)
        reports[name] = {
            "checkpoint_path": str(checkpoint_path.resolve()),
            "checkpoint_role": "post_joint_epoch_final_checkpoint",
            "recomputed_reference_view": int(inference.reference_view),
            "recomputed_transport_costs": list(inference.transport_costs),
            "reproduction": {
                "saved_fused_shape": list(saved_fused.shape),
                "recomputed_fused_shape": list(recomputed_fused.shape),
                "max_absolute_embedding_difference": embedding_delta,
                "predictions_saved_shape": list(saved_predictions.shape),
                "prediction_mismatches": prediction_mismatches,
                "embeddings_allclose_at_1e_6": bool(np.allclose(recomputed_fused, saved_fused, atol=ATOL, rtol=RTOL)),
                "predictions_exact": prediction_mismatches == 0,
            },
            "inference_matching_diagnostics": inference.matching_diagnostics,
            "geometry": geometry,
        }
        saved_stage_info[name] = {
            "diagnostic_snapshot_names": [item.get("snapshot") for item in snapshots],
            "initialization_stage_snapshot": initialization_name,
            "post_joint_snapshot": final_name,
            "initialization_checkpoint_available": False,
            "checkpoint_files_in_run": sorted(path.name for path in run_dir.glob("*.pt")),
            "initial_snapshot_recomputation_limitation": (
                "No initialization-stage model checkpoint, centers array, or fused embedding array was saved. "
                "Initialization diagnostics can be cited from diagnostics.json but cannot be recomputed or subjected to per-center distance analysis without substituting another model state."
            ),
        }

    output_root = ROOT / "experiments" / "diagnostics"
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = output_root / f"cicids4_nearest_center_geometry_{stamp}_{uuid.uuid4().hex[:8]}"
    destination.mkdir(exist_ok=False)
    result = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "runs": {name: str(path.resolve()) for name, path in RUNS.items()},
            "base_config": control_config,
            "samples": int(len(selected)),
            "anchor_count": int(mask.sum()),
            "unaligned_count": int((~mask).sum()),
            "view_shapes": [list(view.shape) for view in views],
            "labels_loaded": False,
            "canonical_row_mappings_loaded": False,
            "initialization_stage_checkpoint_availability": saved_stage_info,
            "inference": "Existing predict_four_view implementation; it selects the reference by transport cost and realigns only through incident plans. The adapter's alignment mask defines common anchors; no unaligned positional equality is treated as correspondence.",
        },
        "post_joint_checkpoints": reports,
    }
    (destination / "geometry_audit.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(run())
