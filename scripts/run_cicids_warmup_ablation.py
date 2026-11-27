"""Run a label-free, one-epoch CICIDS four-view reconstruction-warmup ablation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import uuid

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from datasets.cicids2017 import DEFAULT_CICIDS_ROOT, load_cicids2017_experiment  # noqa: E402
from losses.four_view_graph import graph_laplacian_loss  # noqa: E402
from losses.paper_objectives import reconstruction_loss  # noqa: E402
from matching.four_view_matching import four_view_matching_loss  # noqa: E402
from models.four_view_mvdot import FourViewMvDOT  # noqa: E402
from scripts.run_cicids_four_view_instrumented import _json_write, _snapshot  # noqa: E402
from scripts.run_cicids_four_view_smoke import (  # noqa: E402
    _initialize_barycenter,
    _select_mask_balanced_rows,
    _transport_center_gradient,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cicids2017_10000_smoke.json"
DEFAULT_CONTROL_RUN = REPO_ROOT / "experiments" / "cicids4_diagnostic_20261017T175415522511Z_135ddbb3"
WARMUP_EPOCHS = 5
WARMUP_BATCH_SIZE = 512


def _state_copy(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _verify_warmup_scope(before: dict, after: dict, model: FourViewMvDOT) -> dict:
    autoencoder_names = {name for name, _ in model.named_parameters() if name.startswith("autoencoders.")}
    mapping_names = {name for name, _ in model.named_parameters() if name.startswith("mapping.")}
    center_name = "centers"
    buffer_names = set(after) - set(dict(model.named_parameters()))
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    if not changed or not changed.issubset(autoencoder_names):
        raise RuntimeError(f"Warmup changed unexpected model state: {sorted(changed - autoencoder_names)}")
    if not mapping_names or mapping_names.intersection(changed):
        raise RuntimeError("Shared mapping changed during reconstruction warmup")
    if center_name in changed or "masses" in changed:
        raise RuntimeError("Centers or barycenter masses changed during reconstruction warmup")
    if any(name not in autoencoder_names for name in changed):
        raise RuntimeError("A non-autoencoder parameter changed during reconstruction warmup")
    return {
        "changed_parameter_names": sorted(changed),
        "changed_only_autoencoders": True,
        "shared_mapping_bitwise_unchanged": all(torch.equal(before[name], after[name]) for name in mapping_names),
        "centers_bitwise_unchanged": torch.equal(before[center_name], after[center_name]),
        "masses_bitwise_unchanged": torch.equal(before["masses"], after["masses"]),
        "nonparameter_buffers_bitwise_unchanged": all(torch.equal(before[name], after[name]) for name in buffer_names),
        "autoencoder_parameter_count": len(autoencoder_names),
    }


def _run_warmup(model: FourViewMvDOT, views, *, epochs: int, batch_size: int, learning_rate: float, seed: int):
    dataset = TensorDataset(*views)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=0,
    )
    autoencoder_parameters = [parameter for autoencoder in model.autoencoders for parameter in autoencoder.parameters()]
    allowed_ids = {id(parameter) for parameter in autoencoder_parameters}
    optimizer = torch.optim.Adam(autoencoder_parameters, lr=learning_rate)
    optimizer_ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if not autoencoder_parameters or len(optimizer_ids) != len(allowed_ids) or set(optimizer_ids) != allowed_ids:
        raise RuntimeError("Reconstruction-warmup optimizer includes parameters outside the autoencoders")
    before = _state_copy(model)
    history = []
    for epoch in range(epochs):
        model.train()
        total, rows, updates = 0.0, 0, 0
        for batch in loader:
            batch_views = [view.to(device=views[0].device, dtype=torch.float32) for view in batch]
            optimizer.zero_grad(set_to_none=True)
            _, reconstructions, _ = model.encode_views(batch_views)
            loss = sum(F.mse_loss(reconstruction, view) for reconstruction, view in zip(batch_views, reconstructions))
            if not torch.isfinite(loss):
                raise RuntimeError("Warmup reconstruction loss is non-finite")
            loss.backward()
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in autoencoder_parameters):
                raise RuntimeError("Warmup produced a missing or non-finite autoencoder gradient")
            optimizer.step()
            total += float(loss.detach()) * batch_views[0].shape[0]
            rows += batch_views[0].shape[0]
            updates += 1
        history.append({
            "epoch": epoch + 1,
            "reconstruction_loss": total / max(rows, 1),
            "rows_seen": rows,
            "optimizer_updates": updates,
            "objective": "sum of per-view mean-squared reconstruction errors",
        })
    after = _state_copy(model)
    scope = _verify_warmup_scope(before, after, model)
    return history, scope


def _joint_epoch(model, views, aligned_mask, training: dict, seed: int) -> dict:
    model.train()
    output = model(views)
    plans = model.compute_transport_plans(
        output["costs"], epsilon=float(training["transport_epsilon"]),
        iterations=int(training["transport_iterations"]),
    )
    reconstruction = reconstruction_loss(views, output["reconstructions"])
    transport = sum((plan.detach() * cost).sum() for plan, cost in zip(plans, output["costs"]))
    graph = sum(
        graph_laplacian_loss(latent, neighbors=int(training["graph_neighbors"]))
        for latent in output["latents"]
    )
    transport_distances = torch.stack([(plan.detach() * cost.detach()).sum() for plan, cost in zip(plans, output["costs"])])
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
    graph_weighted = float(training["graph_weight"]) * graph
    loss = reconstruction + transport + graph_weighted + matching
    if not torch.isfinite(loss):
        raise RuntimeError("Joint training loss is non-finite")
    center_gradient = _transport_center_gradient(model.centers, output["costs"], plans)
    center_before = model.centers.detach().clone()
    optimizer = torch.optim.Adam(
        [parameter for name, parameter in model.named_parameters() if name != "centers"],
        lr=float(training["learning_rate"]),
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
        raise RuntimeError("Joint update has missing or non-finite gradients")
    before = [parameter.detach().clone() for parameter in parameters]
    optimizer.step()
    optimizer_delta = float(torch.sqrt(sum((parameter.detach() - old).square().sum() for parameter, old in zip(parameters, before))).item())
    if not np.isfinite(optimizer_delta) or optimizer_delta <= 0:
        raise RuntimeError("Joint optimizer did not make a finite nonzero update")
    with torch.no_grad():
        model.centers.add_(center_gradient, alpha=-float(training["center_learning_rate"]))
        model.project_centers_()
        mass_before = model.masses.detach().clone()
        model.update_masses_from_plans_(plans, momentum=float(training["mass_momentum"]))
    return {
        "epoch": 1,
        "pre_update_losses": {
            "total": float(loss.detach()), "reconstruction": float(reconstruction.detach()),
            "transport": float(transport.detach()), "graph_raw": float(graph.detach()),
            "graph_weight": float(training["graph_weight"]), "graph_weighted": float(graph_weighted.detach()),
            "matching": float(matching.detach()),
        },
        "matching_diagnostics": matching_diagnostics,
        "optimizer_updates": 1,
        "optimizer_update_l2_norm": optimizer_delta,
        "explicit_center_update_norm": float((model.centers.detach() - center_before).norm()),
        "mass_update_l2_norm": float((model.masses.detach() - mass_before).norm()),
    }


def run(config_path: Path, cicids_root: Path, control_run: Path, warmup_epochs: int = WARMUP_EPOCHS, warmup_batch_size: int = WARMUP_BATCH_SIZE) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    control_run = control_run.resolve()
    control_metadata = json.loads((control_run / "metadata.json").read_text(encoding="utf-8"))
    if config != control_metadata["config"]:
        raise ValueError("Warmup config must exactly match the verified control config")
    reproduction = control_metadata.get("final_reproduction", {})
    if not reproduction.get("predictions_exact") or not reproduction.get("fused_embeddings_allclose"):
        raise RuntimeError("Control run has not passed saved-output reproduction checks")
    if warmup_epochs < 1 or warmup_batch_size < 2:
        raise ValueError("Warmup epochs and batch size must be positive")

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(config.get("device", "cpu"))
    full_views, full_mask = load_cicids2017_experiment(float(config["alignment_rate"]), cicids_root)
    selected = _select_mask_balanced_rows(full_mask, int(config["subset_size"]), int(config["aligned_subset_count"]))
    views = [x.index_select(0, selected).to(device) for x in full_views]
    aligned_mask = full_mask.index_select(0, selected).to(device)
    del full_views, full_mask
    model_config = config["model"]
    model = FourViewMvDOT(
        input_dims=model_config["input_dims"], num_clusters=int(model_config["num_clusters"]),
        latent_dim=int(model_config["latent_dim"]), hidden_dims=tuple(model_config["hidden_dims"]),
    ).to(device)
    training = dict(config["training"])
    training["seed"] = seed

    snapshots = []
    pre_warmup = _snapshot(model, views, aligned_mask, training, "before_warmup_random_centers")
    snapshots.append(pre_warmup)
    warmup_history, warmup_scope = _run_warmup(
        model, views, epochs=warmup_epochs, batch_size=warmup_batch_size,
        learning_rate=float(training["learning_rate"]), seed=seed,
    )
    after_warmup = _snapshot(model, views, aligned_mask, training, "after_warmup_before_barycenter_initialization")
    snapshots.append(after_warmup)

    _initialize_barycenter(model, views, seed=seed, iterations=10)
    after_initialization = _snapshot(model, views, aligned_mask, training, "after_post_warmup_barycenter_initialization")
    snapshots.append(after_initialization)
    joint_record = _joint_epoch(model, views, aligned_mask, training, seed)
    after_joint = _snapshot(model, views, aligned_mask, training, "after_one_joint_epoch")
    snapshots.append(after_joint)

    final_predictions = after_joint.pop("_predictions")
    final_fused = after_joint.pop("_fused_embeddings")
    for record in snapshots[:-1]:
        record.pop("_predictions", None)
        record.pop("_fused_embeddings", None)

    root = REPO_ROOT / "experiments"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / f"cicids4_warmup_ablation_{stamp}_{uuid.uuid4().hex[:8]}"
    destination.mkdir(parents=False, exist_ok=False)
    metadata = {
        "config": config, "config_path": str(config_path.resolve()),
        "control_run": str(control_run), "cicids_root": str(cicids_root.resolve()),
        "seed": seed, "alignment_rate": float(config["alignment_rate"]),
        "selected_rows": int(len(selected)), "anchor_count": int(aligned_mask.sum()),
        "unaligned_count": int((~aligned_mask).sum()),
        "view_shapes": [list(view.shape) for view in views],
        "labels_loaded": False, "canonical_row_mappings_loaded": False,
        "warmup": {
            "epochs": warmup_epochs, "batch_size": warmup_batch_size,
            "drop_last": True, "updates_per_epoch": len(views[0]) // warmup_batch_size,
            "total_optimizer_updates": sum(x["optimizer_updates"] for x in warmup_history),
            "optimizer": "Adam over only autoencoders.* parameters",
            "learning_rate": float(training["learning_rate"]),
            "objective": "sum of the four per-view MSE reconstruction losses",
            "shuffle_rng": "global PyTorch RNG seeded with the experiment seed, matching the reference entry point's DataLoader pattern",
            "parameter_scope_verification": warmup_scope,
        },
        "order": [
            "same seeded random model construction as control",
            "5 reconstruction-only autoencoder warmup epochs",
            "barycenter initialization from post-warmup encoder latents using the existing spherical k-means helper, seed unchanged, 10 iterations",
            "one joint full-batch epoch using the unchanged smoke objective and explicit center/mass updates",
        ],
        "joint_optimizer": "Adam over all named parameters except centers; centers updated explicitly from fixed-plan transport gradient; masses updated explicitly from transport plans",
        "joint_optimizer_updates": 1,
        "explicit_center_updates": 1,
        "explicit_mass_updates": 1,
        "paper_order_source": "scripts/train_paper_mvdot.py: warmup_autoencoders -> initialize_barycenter -> build_joint_optimizer -> joint epochs",
        "warmup_source_semantics": "training.paper_training.warmup_autoencoders uses Adam on autoencoder parameters only and sums per-view batch MSE; four-view adaptation retains that definition with four views",
        "paper_fidelity_note": control_metadata.get("paper_fidelity_note"),
    }
    _json_write(destination / "metadata.json", metadata)
    _json_write(destination / "diagnostics.json", {"snapshots": snapshots})
    _json_write(destination / "warmup_history.json", {"epochs": warmup_history})
    _json_write(destination / "joint_training.json", joint_record)
    np.save(destination / "predictions.npy", final_predictions, allow_pickle=False)
    np.save(destination / "fused_embeddings.npy", final_fused, allow_pickle=False)
    torch.save({"model_state_dict": model.state_dict()}, destination / "checkpoint.pt")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cicids-root", type=Path, default=DEFAULT_CICIDS_ROOT)
    parser.add_argument("--control-run", type=Path, default=DEFAULT_CONTROL_RUN)
    parser.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS)
    parser.add_argument("--warmup-batch-size", type=int, default=WARMUP_BATCH_SIZE)
    args = parser.parse_args()
    print(run(args.config, args.cicids_root, args.control_run, args.warmup_epochs, args.warmup_batch_size))


if __name__ == "__main__":
    main()
