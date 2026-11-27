"""Bounded real-data integration smoke run for the separate four-view adapter."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import torch

# Support both ``python -m scripts.run_cicids_four_view_smoke`` and direct
# script invocation by making the repository root importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.cicids2017 import DEFAULT_CICIDS_ROOT, load_cicids2017_experiment
from evaluation.four_view_inference import predict_four_view
from losses.four_view_graph import graph_laplacian_loss
from losses.paper_objectives import reconstruction_loss
from matching.four_view_matching import four_view_matching_loss
from models.four_view_mvdot import FourViewMvDOT
from ot.paper_sinkhorn import sinkhorn


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "cicids2017_smoke.json"


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _create_output_dir(experiments_root: Path, requested: Path | None) -> Path:
    experiments_root.mkdir(parents=True, exist_ok=True)
    if requested is not None:
        target = requested.resolve()
        root = experiments_root.resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"Output directory must be under {root}")
        target.mkdir(parents=True, exist_ok=False)
        return target
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = experiments_root / f"cicids4_smoke_{stamp}_{uuid.uuid4().hex[:8]}"
    target.mkdir(parents=False, exist_ok=False)
    return target


def _select_mask_balanced_rows(mask: torch.Tensor, subset_size: int, aligned_count: int) -> torch.Tensor:
    if subset_size < 4 or subset_size % 2:
        raise ValueError("subset_size must be an even integer of at least four")
    if aligned_count < 1 or aligned_count >= subset_size:
        raise ValueError("aligned_subset_count must leave aligned and unaligned rows")
    unaligned_count = subset_size - aligned_count
    aligned_indices = torch.nonzero(mask, as_tuple=False).flatten()
    unaligned_indices = torch.nonzero(~mask, as_tuple=False).flatten()
    if aligned_indices.numel() < aligned_count or unaligned_indices.numel() < unaligned_count:
        raise ValueError("Requested balanced subset is not supported by the loaded alignment mask")
    selected = torch.cat((aligned_indices[:aligned_count], unaligned_indices[:unaligned_count]))
    return selected.sort().values


def _transport_center_gradient(centers, costs, plans):
    """Fixed-plan transport gradient from the reference trainer's update rule."""
    objective = sum((plan.detach() * cost).sum() for plan, cost in zip(plans, costs))
    return torch.autograd.grad(objective, centers, retain_graph=True)[0].detach()


@torch.no_grad()
def _initialize_barycenter(model, views, seed: int, iterations: int = 10) -> None:
    """Initialize centers from detached latents without retaining a forward graph."""
    initial_outputs = model(views)
    initialization_latents = tuple(latent.detach() for latent in initial_outputs["latents"])
    model.initialize_spherical_kmeans(
        initialization_latents, seed=seed, iterations=iterations
    )
    model.project_centers_()
    del initialization_latents, initial_outputs


def run(config_path: Path, cicids_root: Path, output_dir: Path | None = None) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(config.get("device", "cpu"))
    if device.type != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device is unavailable: {device}")

    alignment_rate = float(config["alignment_rate"])
    full_views, full_mask = load_cicids2017_experiment(alignment_rate, cicids_root)
    subset_rows = _select_mask_balanced_rows(
        full_mask,
        int(config["subset_size"]),
        int(config["aligned_subset_count"]),
    )
    views = [view.index_select(0, subset_rows).to(device) for view in full_views]
    aligned_mask = full_mask.index_select(0, subset_rows).to(device)
    del full_views, full_mask
    if len(views) != 4 or [view.shape[1] for view in views] != [7, 16, 14, 23]:
        raise RuntimeError("Loaded CICIDS views do not have the expected four-view dimensions")
    if len({view.shape[0] for view in views}) != 1 or not all(torch.isfinite(view).all() for view in views):
        raise RuntimeError("Selected CICIDS views have incompatible counts or non-finite values")

    model_config = config["model"]
    model = FourViewMvDOT(
        input_dims=model_config["input_dims"],
        num_clusters=int(model_config["num_clusters"]),
        latent_dim=int(model_config["latent_dim"]),
        hidden_dims=tuple(model_config["hidden_dims"]),
    ).to(device)
    _initialize_barycenter(model, views, seed=seed, iterations=10)
    optimizer = torch.optim.Adam(
        [parameter for name, parameter in model.named_parameters() if name != "centers"],
        lr=float(config["training"]["learning_rate"]),
    )
    training = config["training"]
    epoch_records: list[dict] = []
    optimizer_updated = False
    optimizer_update_l2_norm = 0.0
    marginal_max_residual = 0.0

    for epoch in range(int(training["epochs"])):
        model.train()
        output = model(views)
        plans = model.compute_transport_plans(
            output["costs"],
            epsilon=float(training["transport_epsilon"]),
            iterations=int(training["transport_iterations"]),
        )
        row_target = torch.full(
            (views[0].shape[0],), 1.0 / views[0].shape[0], device=device, dtype=views[0].dtype
        )
        for plan in plans:
            marginal_max_residual = max(
                marginal_max_residual,
                float((plan.sum(dim=1) - row_target).abs().max().item()),
                float((plan.sum(dim=0) - model.masses).abs().max().item()),
            )
        reconstruction = reconstruction_loss(views, output["reconstructions"])
        transport = sum((plan.detach() * cost).sum() for plan, cost in zip(plans, output["costs"]))
        graph = sum(
            graph_laplacian_loss(latent, neighbors=int(training["graph_neighbors"]))
            for latent in output["latents"]
        )
        transport_distances = torch.stack([
            (plan.detach() * cost.detach()).sum() for plan, cost in zip(plans, output["costs"])
        ])
        reliability = (transport_distances + 1e-8).reciprocal()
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
            fallback_seed=seed,
        )
        loss = reconstruction + transport + float(training["graph_weight"]) * graph + matching
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss is non-finite")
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
            raise RuntimeError("Optimizer step did not produce a finite nonzero parameter update")
        optimizer_updated = True
        with torch.no_grad():
            model.centers.add_(center_gradient, alpha=-float(training["center_learning_rate"]))
            model.project_centers_()
            model.update_masses_from_plans_(plans, momentum=float(training["mass_momentum"]))
        epoch_records.append({
            "epoch": epoch + 1,
            "total_loss": float(loss.detach().item()),
            "reconstruction_loss": float(reconstruction.detach().item()),
            "transport_loss": float(transport.detach().item()),
            "graph_loss": float(graph.detach().item()),
            "matching_loss": float(matching.detach().item()),
            "matching_pairs": matching_diagnostics,
            "optimizer_updated": True,
            "optimizer_update_l2_norm": optimizer_update_l2_norm,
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
        fallback_seed=seed,
    )
    if not torch.isfinite(inference.fused_embeddings).all():
        raise RuntimeError("Inference produced non-finite fused embeddings")
    if inference.predictions.shape != (len(subset_rows),):
        raise RuntimeError("Inference predictions have an unexpected shape")
    if not optimizer_updated:
        raise RuntimeError("Smoke run did not execute an optimizer update")

    experiments_root = REPO_ROOT / "experiments"
    destination = _create_output_dir(experiments_root, output_dir)
    metrics = {
        "alignment_rate": alignment_rate,
        "samples": len(subset_rows),
        "aligned_samples": int(aligned_mask.sum().item()),
        "unaligned_samples": int((~aligned_mask).sum().item()),
        "view_shapes": [list(view.shape) for view in views],
        "fused_shape": list(inference.fused_embeddings.shape),
        "prediction_shape": list(inference.predictions.shape),
        "reference_view_index": inference.reference_view,
        "transport_costs": list(inference.transport_costs),
        "transport_marginal_max_residual": marginal_max_residual,
        "optimizer_updated": optimizer_updated,
        "optimizer_update_l2_norm": optimizer_update_l2_norm,
        "epochs": epoch_records,
        "inference_matching_pairs": inference.matching_diagnostics,
        "finite_fused_embeddings": bool(torch.isfinite(inference.fused_embeddings).all()),
        "labels_loaded": False,
        "hidden_row_mappings_loaded": False,
    }
    if not all(np.isfinite(value) for value in [
        metrics["transport_marginal_max_residual"], *metrics["transport_costs"],
        metrics["optimizer_update_l2_norm"],
        *[record[key] for record in epoch_records for key in (
            "total_loss", "reconstruction_loss", "transport_loss", "graph_loss", "matching_loss",
            "optimizer_update_l2_norm",
        )],
    ]):
        raise RuntimeError("Smoke run produced non-finite metrics")

    metadata = {
        "config": config,
        "config_path": str(config_path.resolve()),
        "cicids_root": str(cicids_root.resolve()),
        "source_alignment_rate": alignment_rate,
        "selected_rows": len(subset_rows),
        "subset_selection": "first configured counts by common anchor mask, then sorted positions",
        "selected_row_positions_saved": False,
        "labels_or_hidden_mappings_used": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "paper_fidelity_note": "Smoke wiring check only; pairwise plans and star inference are documented four-view approximations, not exact paper equivalence.",
    }
    _write_json(destination / "metadata.json", metadata)
    _write_json(destination / "metrics.json", metrics)
    with (destination / "training.jsonl").open("w", encoding="utf-8") as stream:
        for record in epoch_records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    np.save(destination / "predictions.npy", inference.predictions.cpu().numpy(), allow_pickle=False)
    np.save(destination / "fused_embeddings.npy", inference.fused_embeddings.cpu().numpy(), allow_pickle=False)
    torch.save({"model_state_dict": model.state_dict()}, destination / "checkpoint.pt")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cicids-root", type=Path, default=DEFAULT_CICIDS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output = run(args.config, args.cicids_root, args.output_dir)
    print(f"Smoke outputs: {output}")


if __name__ == "__main__":
    main()
