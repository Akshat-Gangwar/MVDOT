"""Instrumented, trajectory-preserving CICIDS four-view smoke run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from datasets.cicids2017 import DEFAULT_CICIDS_ROOT, load_cicids2017_experiment  # noqa: E402
from evaluation.four_view_inference import predict_four_view  # noqa: E402
from losses.four_view_graph import graph_laplacian_loss  # noqa: E402
from losses.paper_objectives import reconstruction_loss  # noqa: E402
from matching.four_view_matching import four_view_matching_loss  # noqa: E402
from models.four_view_mvdot import FourViewMvDOT  # noqa: E402
from scripts.run_cicids_four_view_smoke import (  # noqa: E402
    _initialize_barycenter,
    _select_mask_balanced_rows,
    _transport_center_gradient,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cicids2017_10000_smoke.json"
DEFAULT_REFERENCE_RUN = REPO_ROOT / "experiments" / (
    "cicids4_10000_smoke_20261017T164655559Z_32385169"
)
COMPARISON_ATOL = 1e-6
COMPARISON_RTOL = 1e-6


def _json_write(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _make_output_dir() -> Path:
    root = REPO_ROOT / "experiments"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / f"cicids4_diagnostic_{stamp}_{uuid.uuid4().hex[:8]}"
    destination.mkdir(parents=False, exist_ok=False)
    return destination


def _counts(values: np.ndarray, k: int) -> list[int]:
    return np.bincount(np.asarray(values, dtype=np.int64), minlength=k).astype(int).tolist()


def _quantiles(values: np.ndarray) -> dict[str, float]:
    q = np.quantile(np.asarray(values), [0.0, 0.05, 0.5, 0.95, 1.0])
    return dict(zip(("min", "p05", "median", "p95", "max"), map(float, q)))


@torch.no_grad()
def _snapshot(model, views, aligned_mask, training: dict, snapshot_name: str) -> dict:
    """Read-only recomputation of existing objectives and inference diagnostics."""
    was_training = model.training
    model.eval()
    try:
        output = model(views)
        plans = model.compute_transport_plans(
            output["costs"],
            epsilon=float(training["transport_epsilon"]),
            iterations=int(training["transport_iterations"]),
        )
        reconstruction = reconstruction_loss(views, output["reconstructions"])
        transport = sum(
            (plan.detach() * cost).sum()
            for plan, cost in zip(plans, output["costs"])
        )
        graph = sum(
            graph_laplacian_loss(latent, neighbors=int(training["graph_neighbors"]))
            for latent in output["latents"]
        )
        distances = torch.stack([
            (plan.detach() * cost.detach()).sum()
            for plan, cost in zip(plans, output["costs"])
        ])
        reliability = (distances + 1e-8).reciprocal()
        reliability = reliability / reliability.sum().clamp_min(1e-12)
        matching, matching_diagnostics = four_view_matching_loss(
            output["posteriors"],
            output["anchor_affinities"],
            aligned_mask,
            view_reliability=reliability,
            graph_neighbors=int(training["matching_neighbors"]),
            matching_epsilon=float(training["matching_epsilon"]),
            sinkhorn_iterations=int(training["matching_iterations"]),
            marginal_tolerance=float(training["matching_marginal_tolerance"]),
            chunk_size=int(training["matching_chunk_size"]),
            fallback_seed=int(training.get("seed", 0)),
        )
        graph_weighted = float(training["graph_weight"]) * graph
        total = reconstruction + transport + graph_weighted + matching
        row_target = torch.full(
            (views[0].shape[0],), 1.0 / views[0].shape[0],
            device=views[0].device, dtype=views[0].dtype,
        )
        transport_residuals = []
        for index, plan in enumerate(plans):
            transport_residuals.append({
                "view_index": index,
                "row_max_abs_residual": float((plan.sum(1) - row_target).abs().max()),
                "column_max_abs_residual": float(
                    (plan.sum(0) - model.masses.to(plan.dtype)).abs().max()
                ),
            })

        inference = predict_four_view(
            model,
            views,
            aligned_mask,
            transport_epsilon=float(training["transport_epsilon"]),
            transport_iterations=int(training["transport_iterations"]),
            matching_epsilon=float(training["matching_epsilon"]),
            matching_iterations=int(training["matching_iterations"]),
            marginal_tolerance=float(training["matching_marginal_tolerance"]),
            graph_neighbors=int(training["matching_neighbors"]),
            chunk_size=int(training["matching_chunk_size"]),
            fallback_seed=int(training.get("seed", 0)),
        )
        fused = inference.fused_embeddings
        center_distances = torch.cdist(model.centers, model.centers)
        centers_unit = torch.nn.functional.normalize(model.centers, dim=1)
        center_cosines = centers_unit @ centers_unit.T
        point_distances = torch.cdist(fused, model.centers)
        nearest_two = point_distances.topk(2, dim=1, largest=False).values
        gap = nearest_two[:, 1] - nearest_two[:, 0]
        predictions = inference.predictions
        anchor_mask = aligned_mask
        unaligned_mask = ~aligned_mask
        posterior_records = []
        for index, posterior in enumerate(output["posteriors"]):
            entropy = -(
                posterior.clamp_min(1e-30) * posterior.clamp_min(1e-30).log()
            ).sum(dim=1)
            posterior_records.append({
                "view_index": index,
                "mean_entropy": float(entropy.mean()),
                "mean_max_probability": float(posterior.max(dim=1).values.mean()),
            })

        def split_record(mask: torch.Tensor) -> dict:
            ids = torch.nonzero(mask, as_tuple=False).flatten()
            values = fused.index_select(0, ids).cpu().numpy()
            norms = torch.linalg.vector_norm(fused.index_select(0, ids), dim=1).cpu().numpy()
            local_gap = gap.index_select(0, ids).cpu().numpy()
            nearest = nearest_two[:, 0].index_select(0, ids).cpu().numpy()
            second = nearest_two[:, 1].index_select(0, ids).cpu().numpy()
            return {
                "sample_count": int(ids.numel()),
                "hard_nearest_center_counts": _counts(
                    predictions.index_select(0, ids).cpu().numpy(), model.num_clusters
                ),
                "embedding_norm_quantiles": _quantiles(norms),
                "nearest_center_distance_quantiles": _quantiles(nearest),
                "second_nearest_center_distance_quantiles": _quantiles(second),
                "second_minus_nearest_gap_quantiles": _quantiles(local_gap),
                "fused_embedding_per_dimension_variance": values.var(axis=0, ddof=0).tolist(),
            }

        result = {
            "snapshot": snapshot_name,
            "training_mode_restored": was_training,
            "loss_components": {
                "reconstruction": float(reconstruction),
                "transport": float(transport),
                "graph_raw": float(graph),
                "graph_coefficient": float(training["graph_weight"]),
                "graph_weighted": float(graph_weighted),
                "matching": float(matching),
                "total": float(total),
            },
            "transport_marginal_residuals": transport_residuals,
            "matching_loss_diagnostics": matching_diagnostics,
            "center_pairwise_euclidean_distances": center_distances.cpu().tolist(),
            "center_pairwise_cosine_similarities": center_cosines.cpu().tolist(),
            "fused_embedding": {
                "shape": list(fused.shape),
                "per_dimension_variance": fused.var(dim=0, unbiased=False).cpu().tolist(),
                "norm_quantiles": _quantiles(
                    torch.linalg.vector_norm(fused, dim=1).cpu().numpy()
                ),
            },
            "assignments": {
                "anchors": split_record(anchor_mask),
                "unaligned": split_record(unaligned_mask),
            },
            "per_view_posterior_summary": posterior_records,
            "reference_view_index": int(inference.reference_view),
            "transport_costs": list(inference.transport_costs),
            "inference_matching_diagnostics": inference.matching_diagnostics,
            "finite": bool(
                torch.isfinite(total)
                and torch.isfinite(fused).all()
                and torch.isfinite(center_distances).all()
            ),
        }
        result["_predictions"] = inference.predictions.cpu().numpy()
        result["_fused_embeddings"] = fused.cpu().numpy()
        return result
    finally:
        model.train(was_training)


def run(config_path: Path, cicids_root: Path, reference_run: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    reference_run = reference_run.resolve()
    reference_metadata = json.loads((reference_run / "metadata.json").read_text(encoding="utf-8"))
    if config != reference_metadata["config"]:
        raise ValueError("Diagnostic config differs from the selected reference smoke run")

    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(config.get("device", "cpu"))
    full_views, full_mask = load_cicids2017_experiment(
        float(config["alignment_rate"]), cicids_root
    )
    subset_rows = _select_mask_balanced_rows(
        full_mask, int(config["subset_size"]), int(config["aligned_subset_count"])
    )
    views = [view.index_select(0, subset_rows).to(device) for view in full_views]
    aligned_mask = full_mask.index_select(0, subset_rows).to(device)
    del full_views, full_mask

    model_config = config["model"]
    model = FourViewMvDOT(
        input_dims=model_config["input_dims"],
        num_clusters=int(model_config["num_clusters"]),
        latent_dim=int(model_config["latent_dim"]),
        hidden_dims=tuple(model_config["hidden_dims"]),
    ).to(device)
    _initialize_barycenter(model, views, seed=seed, iterations=10)
    training = config["training"]
    # Set solely for matching's local fallback RNG; the original trainer passes
    # the experiment seed directly and does not draw from global RNG here.
    training = dict(training)
    training["seed"] = seed

    snapshots = []
    initial = _snapshot(model, views, aligned_mask, training, "initialized_before_updates")
    snapshots.append(initial)
    optimizer = torch.optim.Adam(
        [parameter for name, parameter in model.named_parameters() if name != "centers"],
        lr=float(training["learning_rate"]),
    )
    training_records = []
    optimizer_update_l2_norm = 0.0

    # The update body below preserves the existing smoke runner's ordering and
    # computations. Snapshot calls are no-grad, deterministic, and use local RNG.
    for epoch in range(int(training["epochs"])):
        model.train()
        output = model(views)
        plans = model.compute_transport_plans(
            output["costs"], epsilon=float(training["transport_epsilon"]),
            iterations=int(training["transport_iterations"]),
        )
        reconstruction = reconstruction_loss(views, output["reconstructions"])
        transport = sum(
            (plan.detach() * cost).sum()
            for plan, cost in zip(plans, output["costs"])
        )
        graph = sum(
            graph_laplacian_loss(latent, neighbors=int(training["graph_neighbors"]))
            for latent in output["latents"]
        )
        transport_distances = torch.stack([
            (plan.detach() * cost.detach()).sum()
            for plan, cost in zip(plans, output["costs"])
        ])
        reliability = (transport_distances + 1e-8).reciprocal()
        reliability = reliability / reliability.sum().clamp_min(1e-12)
        matching, matching_diagnostics = four_view_matching_loss(
            output["posteriors"], output["anchor_affinities"], aligned_mask,
            view_reliability=reliability,
            graph_neighbors=int(training["matching_neighbors"]),
            matching_epsilon=float(training["matching_epsilon"]),
            sinkhorn_iterations=int(training["matching_iterations"]),
            marginal_tolerance=float(training["matching_marginal_tolerance"]),
            chunk_size=int(training["matching_chunk_size"]), fallback_seed=seed,
        )
        loss = reconstruction + transport + float(training["graph_weight"]) * graph + matching
        center_gradient = _transport_center_gradient(model.centers, output["costs"], plans)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        live_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in live_parameters):
            raise RuntimeError("An optimized model parameter has a missing or non-finite gradient")
        before_step = [parameter.detach().clone() for parameter in live_parameters]
        optimizer.step()
        optimizer_update_l2_norm = float(torch.sqrt(sum(
            (parameter.detach() - previous).square().sum()
            for parameter, previous in zip(live_parameters, before_step)
        )).item())
        if not np.isfinite(optimizer_update_l2_norm) or optimizer_update_l2_norm <= 0:
            raise RuntimeError("Optimizer step did not produce a finite nonzero update")
        with torch.no_grad():
            model.centers.add_(center_gradient, alpha=-float(training["center_learning_rate"]))
            model.project_centers_()
            model.update_masses_from_plans_(plans, momentum=float(training["mass_momentum"]))
        training_records.append({
            "epoch": epoch + 1,
            "pre_update_losses": {
                "total": float(loss.detach()),
                "reconstruction": float(reconstruction.detach()),
                "transport": float(transport.detach()),
                "graph_raw": float(graph.detach()),
                "matching": float(matching.detach()),
            },
            "matching_loss_diagnostics": matching_diagnostics,
            "optimizer_update_l2_norm": optimizer_update_l2_norm,
        })
        snapshot = _snapshot(model, views, aligned_mask, training, f"after_epoch_{epoch + 1}")
        snapshots.append(snapshot)

    saved_predictions = np.load(reference_run / "predictions.npy", allow_pickle=False)
    saved_fused = np.load(reference_run / "fused_embeddings.npy", allow_pickle=False)
    final_predictions = snapshots[-1].pop("_predictions")
    final_fused = snapshots[-1].pop("_fused_embeddings")
    snapshots[0].pop("_predictions")
    snapshots[0].pop("_fused_embeddings")
    prediction_exact = bool(np.array_equal(final_predictions, saved_predictions))
    fused_max_abs_delta = float(np.max(np.abs(final_fused - saved_fused)))
    fused_close = bool(np.allclose(
        final_fused, saved_fused, atol=COMPARISON_ATOL, rtol=COMPARISON_RTOL
    ))
    if not prediction_exact or not fused_close:
        raise RuntimeError(
            "Instrumentation changed or failed to reproduce the reference run: "
            f"predictions_exact={prediction_exact}, fused_max_abs_delta={fused_max_abs_delta}"
        )

    destination = _make_output_dir()
    _json_write(destination / "metadata.json", {
        "config": config,
        "config_path": str(config_path.resolve()),
        "reference_run": str(reference_run),
        "cicids_root": str(cicids_root.resolve()),
        "seed": seed,
        "labels_loaded": False,
        "canonical_row_mappings_loaded": False,
        "snapshot_intervention": "read-only no-grad forwards, deterministic transport/matching/inference; no optimizer or RNG state changes",
        "comparison_tolerance": {"atol": COMPARISON_ATOL, "rtol": COMPARISON_RTOL},
        "final_reproduction": {
            "predictions_exact": prediction_exact,
            "fused_embeddings_allclose": fused_close,
            "fused_embeddings_max_abs_delta": fused_max_abs_delta,
        },
        "paper_fidelity_note": reference_metadata.get("paper_fidelity_note"),
    })
    _json_write(destination / "diagnostics.json", {"snapshots": snapshots})
    _json_write(destination / "training_records.json", {"epochs": training_records})
    np.save(destination / "predictions.npy", final_predictions, allow_pickle=False)
    np.save(destination / "fused_embeddings.npy", final_fused, allow_pickle=False)
    torch.save({"model_state_dict": model.state_dict()}, destination / "checkpoint.pt")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cicids-root", type=Path, default=DEFAULT_CICIDS_ROOT)
    parser.add_argument("--reference-run", type=Path, default=DEFAULT_REFERENCE_RUN)
    args = parser.parse_args()
    print(run(args.config, args.cicids_root, args.reference_run))


if __name__ == "__main__":
    main()
