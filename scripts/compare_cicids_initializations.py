"""Label-free comparison of latent-space and mapped-space center initialization."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from datasets.cicids2017 import DEFAULT_CICIDS_ROOT, load_cicids2017_experiment  # noqa: E402
from evaluation.four_view_inference import (  # noqa: E402
    FourViewInferenceResult,
    _inverse_cost_weights,
    predict_four_view,
    realign_pair_embeddings,
)
from matching.four_view_matching import four_view_matching_loss, solve_sparse_pair_matching  # noqa: E402
from models.four_view_mvdot import FourViewMvDOT  # noqa: E402
from scripts.run_cicids_four_view_smoke import _initialize_barycenter, _select_mask_balanced_rows  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cicids2017_10000_smoke.json"
DEFAULT_REFERENCE_DIAGNOSTIC = REPO_ROOT / "experiments" / (
    "cicids4_diagnostic_20261017T172134246824Z_8199a763"
)
COMPARISON_ATOL = 1e-6
COMPARISON_RTOL = 1e-6


def _quantiles(values: np.ndarray) -> dict[str, float]:
    names = ("min", "p05", "median", "p95", "max")
    return dict(zip(names, map(float, np.quantile(values, [0, .05, .5, .95, 1]))))


def _cluster_counts(predictions: np.ndarray, mask: np.ndarray, k: int) -> dict:
    result = {}
    for name, selected in (("anchors", mask), ("unaligned", ~mask)):
        result[name] = np.bincount(predictions[selected], minlength=k).astype(int).tolist()
    return result


@torch.no_grad()
def _predict_with_fixed_reference(model, views, aligned_mask, config: dict, reference: int):
    """Diagnostic counterfactual that follows inference but holds its reference fixed."""
    if reference not in range(4):
        raise ValueError("fixed reference must be one of the four view indices")
    was_training = model.training
    model.eval()
    try:
        output = model(views)
        common = output["common"]
        plans = model.compute_transport_plans(
            output["costs"], epsilon=float(config["transport_epsilon"]),
            iterations=int(config["transport_iterations"]),
        )
        costs = tuple(float((plan * cost).sum()) for plan, cost in zip(plans, output["costs"]))
        weights = _inverse_cost_weights(costs).to(device=views[0].device)
        aligned_positions = torch.nonzero(aligned_mask, as_tuple=False).flatten()
        unaligned_positions = torch.nonzero(~aligned_mask, as_tuple=False).flatten()
        fused = torch.zeros_like(common[reference])
        for view_index in range(4):
            if aligned_positions.numel():
                fused[aligned_positions] += weights[view_index] * common[view_index][aligned_positions]

        diagnostics = []
        unaligned_count = int(unaligned_positions.numel())
        active_views = {reference}
        if unaligned_count >= 2:
            fused[unaligned_positions] += weights[reference] * common[reference][unaligned_positions]
            for other_index in range(4):
                if other_index == reference:
                    continue
                left_index, right_index = sorted((reference, other_index))
                started = __import__("time").perf_counter()
                try:
                    plan = solve_sparse_pair_matching(
                        output["posteriors"][left_index].index_select(0, unaligned_positions),
                        output["posteriors"][right_index].index_select(0, unaligned_positions),
                        output["anchor_affinities"][left_index].index_select(0, unaligned_positions),
                        output["anchor_affinities"][right_index].index_select(0, unaligned_positions),
                        graph_neighbors=int(config["matching_neighbors"]),
                        matching_epsilon=float(config["matching_epsilon"]),
                        sinkhorn_iterations=int(config["matching_iterations"]),
                        marginal_tolerance=float(config["matching_marginal_tolerance"]),
                        chunk_size=int(config["matching_chunk_size"]),
                        fallback_seed=int(config["seed"]),
                    )
                    other_aligned = realign_pair_embeddings(
                        common[other_index][unaligned_positions], plan,
                        reference_is_left=reference == left_index,
                        unaligned_count=unaligned_count,
                    )
                    fused[unaligned_positions] += weights[other_index] * other_aligned
                    active_views.add(other_index)
                    diagnostics.append({
                        "pair": [left_index, right_index], "reference_view": reference,
                        "candidate_edge_count": plan.diagnostics["candidate_edge_count"],
                        "feasible": plan.diagnostics["feasible"],
                        "converged": plan.diagnostics["converged"],
                        "iterations": plan.diagnostics["iterations"],
                        "row_marginal_residual": plan.diagnostics["row_marginal_residual"],
                        "column_marginal_residual": plan.diagnostics["column_marginal_residual"],
                        "runtime_seconds": __import__("time").perf_counter() - started,
                        "reason": "fixed_reference_diagnostic_realignment",
                    })
                except (ValueError, RuntimeError) as exc:
                    diagnostics.append({
                        "pair": [left_index, right_index], "reference_view": reference,
                        "candidate_edge_count": 0, "feasible": False, "converged": False,
                        "iterations": 0, "row_marginal_residual": 0.0,
                        "column_marginal_residual": 0.0,
                        "runtime_seconds": __import__("time").perf_counter() - started,
                        "reason": f"matching failed: {type(exc).__name__}: {exc}",
                    })
        if unaligned_count:
            denominator = sum(float(weights[i]) for i in active_views)
            fused[unaligned_positions] /= max(denominator, 1e-12)
        predictions = torch.cdist(fused, model.centers).argmin(dim=1)
        return FourViewInferenceResult(
            predictions=predictions, fused_embeddings=fused, reference_view=reference,
            transport_costs=costs, view_weights=weights, matching_diagnostics=diagnostics,
        )
    finally:
        model.train(was_training)


def _diagnose(model, views, aligned_mask, config: dict, variant: str, fixed_reference: int | None = None) -> tuple[dict, dict]:
    model.eval()
    with torch.no_grad():
        output = model(views)
        if fixed_reference is None:
            inference = predict_four_view(
                model, views, aligned_mask,
                transport_epsilon=float(config["transport_epsilon"]),
                transport_iterations=int(config["transport_iterations"]),
                matching_epsilon=float(config["matching_epsilon"]),
                matching_iterations=int(config["matching_iterations"]),
                marginal_tolerance=float(config["matching_marginal_tolerance"]),
                graph_neighbors=int(config["matching_neighbors"]),
                chunk_size=int(config["matching_chunk_size"]),
                fallback_seed=int(config["seed"]),
            )
        else:
            inference = _predict_with_fixed_reference(model, views, aligned_mask, config, fixed_reference)
        costs = torch.stack([
            (plan * cost).sum()
            for plan, cost in zip(
                model.compute_transport_plans(
                    output["costs"],
                    epsilon=float(config["transport_epsilon"]),
                    iterations=int(config["transport_iterations"]),
                ),
                output["costs"],
            )
        ])
        reliability = (costs + 1e-8).reciprocal()
        reliability = reliability / reliability.sum().clamp_min(1e-12)
        matching_loss, training_pairs = four_view_matching_loss(
            output["posteriors"],
            output["anchor_affinities"],
            aligned_mask,
            view_reliability=reliability,
            graph_neighbors=int(config["matching_neighbors"]),
            matching_epsilon=float(config["matching_epsilon"]),
            sinkhorn_iterations=int(config["matching_iterations"]),
            marginal_tolerance=float(config["matching_marginal_tolerance"]),
            chunk_size=int(config["matching_chunk_size"]),
            fallback_seed=int(config["seed"]),
        )

        centers = model.centers
        center_distances = torch.cdist(centers, centers)
        normalized_centers = F.normalize(centers, dim=1)
        center_cosines = normalized_centers @ normalized_centers.T
        fused = inference.fused_embeddings
        point_distances = torch.cdist(fused, centers)
        closest = point_distances.topk(2, dim=1, largest=False).values
        gaps = closest[:, 1] - closest[:, 0]
        predictions = inference.predictions.cpu().numpy().astype(np.int64)
        mask_np = aligned_mask.cpu().numpy()

        posterior_summary = []
        for view_index, posterior in enumerate(output["posteriors"]):
            entropy = -(
                posterior.clamp_min(1e-30) * posterior.clamp_min(1e-30).log()
            ).sum(dim=1)
            posterior_summary.append({
                "view_index": view_index,
                "mean_entropy": float(entropy.mean()),
                "mean_max_probability": float(posterior.max(dim=1).values.mean()),
            })

        distances_np = closest.cpu().numpy()
        gaps_np = gaps.cpu().numpy()
        fused_np = fused.cpu().numpy()
        centers_np = centers.cpu().numpy()
        norm_np = np.linalg.norm(fused_np, axis=1)
        split = {}
        for name, selected in (("anchors", mask_np), ("unaligned", ~mask_np)):
            split[name] = {
                "count": int(selected.sum()),
                "hard_nearest_center_counts": np.bincount(
                    predictions[selected], minlength=model.num_clusters
                ).astype(int).tolist(),
                "nearest_distance_quantiles": _quantiles(distances_np[selected, 0]),
                "second_nearest_distance_quantiles": _quantiles(distances_np[selected, 1]),
                "second_minus_nearest_margin_quantiles": _quantiles(gaps_np[selected]),
            }

        latent_norms = [torch.linalg.vector_norm(x, dim=1).cpu().numpy() for x in output["latents"]]
        common_norms = [torch.linalg.vector_norm(x, dim=1).cpu().numpy() for x in output["common"]]
        result = {
            "variant": variant,
            "reference_mode": "automatic_transport_cost" if fixed_reference is None else "fixed_reference_diagnostic_override",
            "centers": centers_np.tolist(),
            "center_pairwise_euclidean_distances": center_distances.cpu().tolist(),
            "center_pairwise_cosine_similarities": center_cosines.cpu().tolist(),
            "center_norms": torch.linalg.vector_norm(centers, dim=1).cpu().tolist(),
            "per_view_posterior_summary": posterior_summary,
            "fused_embedding": {
                "shape": list(fused_np.shape),
                "mean": fused_np.mean(axis=0).tolist(),
                "variance": fused_np.var(axis=0, ddof=0).tolist(),
                "norm_quantiles": _quantiles(norm_np),
                "nearest_distance_quantiles": _quantiles(distances_np[:, 0]),
                "second_nearest_distance_quantiles": _quantiles(distances_np[:, 1]),
                "second_minus_nearest_margin_quantiles": _quantiles(gaps_np),
            },
            "split_predictions": split,
            "inference": {
                "reference_view_index": int(inference.reference_view),
                "transport_costs": list(inference.transport_costs),
                "view_weights": inference.view_weights.cpu().tolist(),
                "matching_pairs": inference.matching_diagnostics,
            },
            "all_six_training_matching": {
                "raw_loss": float(matching_loss),
                "pairs": training_pairs,
            },
            "pre_normalization_representation_norms": {
                "encoder_latents_by_view": [_quantiles(x) for x in latent_norms],
                "mapped_common_by_view": [_quantiles(x) for x in common_norms],
            },
        }
        arrays = {
            "centers": centers_np.copy(),
            "fused_embeddings": fused_np.copy(),
            "predictions": predictions.copy(),
        }
        return result, arrays


def _assert_close(actual, expected, label: str) -> None:
    if not isinstance(actual, (list, tuple, np.ndarray)):
        actual = list(actual)
    if not isinstance(expected, (list, tuple, np.ndarray)):
        expected = list(expected)
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape or not np.allclose(a, e, atol=COMPARISON_ATOL, rtol=COMPARISON_RTOL):
        raise RuntimeError(f"Control reproduction failed for {label}: actual={a}, expected={e}")


def _quantile_values(record: dict) -> list[float]:
    return [record[key] for key in ("min", "p05", "median", "p95", "max")]


def _verify_control(control: dict, saved_snapshot: dict) -> dict:
    checks = {}
    for name in ("center_pairwise_euclidean_distances", "center_pairwise_cosine_similarities"):
        _assert_close(control[name], saved_snapshot[name], name)
        checks[name] = True
    _assert_close(control["fused_embedding"]["variance"], saved_snapshot["fused_embedding"]["per_dimension_variance"], "fused variance")
    _assert_close(_quantile_values(control["fused_embedding"]["norm_quantiles"]), _quantile_values(saved_snapshot["fused_embedding"]["norm_quantiles"]), "fused norm quantiles")
    checks["fused_embedding_moments_and_norms"] = True
    if control["inference"]["reference_view_index"] != saved_snapshot["reference_view_index"]:
        raise RuntimeError("Control reproduction failed for reference view")
    _assert_close(control["inference"]["transport_costs"], saved_snapshot["transport_costs"], "transport costs")
    checks["reference_selection_and_transport_costs"] = True
    for index, record in enumerate(control["per_view_posterior_summary"]):
        expected = saved_snapshot["per_view_posterior_summary"][index]
        _assert_close([record["mean_entropy"], record["mean_max_probability"]], [expected["mean_entropy"], expected["mean_max_probability"]], f"posterior {index}")
    checks["per_view_posterior_summaries"] = True
    for name in ("anchors", "unaligned"):
        if control["split_predictions"][name]["hard_nearest_center_counts"] != saved_snapshot["assignments"][name]["hard_nearest_center_counts"]:
            raise RuntimeError(f"Control reproduction failed for {name} cluster counts")
        _assert_close(_quantile_values(control["split_predictions"][name]["nearest_distance_quantiles"]), _quantile_values(saved_snapshot["assignments"][name]["nearest_center_distance_quantiles"]), f"{name} nearest distances")
        _assert_close(_quantile_values(control["split_predictions"][name]["second_nearest_distance_quantiles"]), _quantile_values(saved_snapshot["assignments"][name]["second_nearest_center_distance_quantiles"]), f"{name} second distances")
        _assert_close(_quantile_values(control["split_predictions"][name]["second_minus_nearest_margin_quantiles"]), _quantile_values(saved_snapshot["assignments"][name]["second_minus_nearest_gap_quantiles"]), f"{name} margins")
    checks["split_counts_and_distance_margins"] = True
    saved_pairs = saved_snapshot["inference_matching_diagnostics"]
    if len(control["inference"]["matching_pairs"]) != len(saved_pairs):
        raise RuntimeError("Control reproduction failed for inference matching pair count")
    for actual, expected in zip(control["inference"]["matching_pairs"], saved_pairs):
        for key in ("pair", "candidate_edge_count", "feasible", "converged", "iterations"):
            if (list(actual[key]) if key == "pair" else actual[key]) != expected[key]:
                raise RuntimeError(f"Control inference matching mismatch for {key}")
        _assert_close([actual["row_marginal_residual"], actual["column_marginal_residual"]], [expected["row_marginal_residual"], expected["column_marginal_residual"]], "inference marginals")
    checks["inference_matching_feasibility_and_marginals"] = True
    return checks


def run(config_path: Path, cicids_root: Path, reference_diagnostic: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    reference_diagnostic = reference_diagnostic.resolve()
    reference_metadata = json.loads((reference_diagnostic / "metadata.json").read_text(encoding="utf-8"))
    if config != reference_metadata["config"]:
        raise ValueError("Config differs from the existing instrumented CICIDS run")
    saved_snapshots = json.loads((reference_diagnostic / "diagnostics.json").read_text(encoding="utf-8"))["snapshots"]
    saved_initial = next(x for x in saved_snapshots if x["snapshot"] == "initialized_before_updates")

    seed = int(config["seed"])
    diagnostic_config = dict(config["training"])
    diagnostic_config["seed"] = seed
    all_views, all_mask = load_cicids2017_experiment(float(config["alignment_rate"]), cicids_root)
    selected = _select_mask_balanced_rows(all_mask, int(config["subset_size"]), int(config["aligned_subset_count"]))
    views = [view.index_select(0, selected) for view in all_views]
    aligned = all_mask.index_select(0, selected)
    del all_views, all_mask

    model_config = config["model"]
    def create_model():
        torch.manual_seed(seed)
        return FourViewMvDOT(
            input_dims=model_config["input_dims"],
            num_clusters=int(model_config["num_clusters"]),
            latent_dim=int(model_config["latent_dim"]),
            hidden_dims=tuple(model_config["hidden_dims"]),
        )

    control_model = create_model()
    _initialize_barycenter(control_model, views, seed=seed, iterations=10)
    control_state = {k: v.detach().clone() for k, v in control_model.state_dict().items()}
    control_report, control_arrays = _diagnose(control_model, views, aligned, diagnostic_config, "A_existing_latent_space_control")
    control_verification = _verify_control(control_report, saved_initial)

    mapped_model = create_model()
    with torch.no_grad():
        initial_output = mapped_model(views)
        mapped_norms = [torch.linalg.vector_norm(h, dim=1).cpu().numpy() for h in initial_output["common"]]
        mapped_model.initialize_spherical_kmeans(
            tuple(h.detach() for h in initial_output["common"]), seed=seed, iterations=10
        )
        mapped_model.project_centers_()
    mapped_state = {k: v.detach().clone() for k, v in mapped_model.state_dict().items()}
    noncenter_names = [k for k in control_state if k not in {"centers", "masses"}]
    shared_noncenter_parameters_identical = all(torch.equal(control_state[k], mapped_state[k]) for k in noncenter_names)
    if not shared_noncenter_parameters_identical:
        raise RuntimeError("The control and mapped-space variants do not share identical initial network parameters")
    if not torch.equal(mapped_model.masses, torch.full_like(mapped_model.masses, 1.0 / model_config["num_clusters"])):
        raise RuntimeError("Mapped-space initialization did not preserve uniform barycenter masses")
    mapped_report, mapped_arrays = _diagnose(mapped_model, views, aligned, diagnostic_config, "B_mapped_space_experiment")
    mapped_report["pre_normalization_representation_norms"]["mapped_common_by_view"] = [
        _quantiles(norms) for norms in mapped_norms
    ]

    control_reference = control_report["inference"]["reference_view_index"]
    mapped_reference = mapped_report["inference"]["reference_view_index"]
    fixed_reference = control_reference
    control_fixed_report, control_fixed_arrays = _diagnose(
        control_model, views, aligned, diagnostic_config,
        "C1_control_with_common_fixed_reference", fixed_reference=fixed_reference,
    )
    mapped_fixed_report, mapped_fixed_arrays = _diagnose(
        mapped_model, views, aligned, diagnostic_config,
        "C2_mapped_space_with_common_fixed_reference", fixed_reference=fixed_reference,
    )
    if control_fixed_report["inference"]["reference_view_index"] != fixed_reference or mapped_fixed_report["inference"]["reference_view_index"] != fixed_reference:
        raise RuntimeError("The fixed-reference diagnostic failed to hold the requested reference")
    fixed_path_matches_control = np.array_equal(control_arrays["predictions"], control_fixed_arrays["predictions"])
    fixed_path_embedding_max_abs_delta = float(np.max(np.abs(
        control_arrays["fused_embeddings"] - control_fixed_arrays["fused_embeddings"]
    )))
    if not fixed_path_matches_control or fixed_path_embedding_max_abs_delta > COMPARISON_ATOL:
        raise RuntimeError("Fixed-reference diagnostic did not reproduce standard inference when using its selected reference")
    output_root = REPO_ROOT / "experiments" / "diagnostics"
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = output_root / f"cicids4_initialization_comparison_{stamp}_{uuid.uuid4().hex[:8]}"
    destination.mkdir(exist_ok=False)
    metadata = {
        "config": config,
        "config_path": str(config_path.resolve()),
        "cicids_root": str(cicids_root.resolve()),
        "reference_instrumented_run": str(reference_diagnostic),
        "seed": seed,
        "selected_rows": int(len(selected)),
        "anchor_count": int(aligned.sum()),
        "unaligned_count": int((~aligned).sum()),
        "feature_shapes": [list(view.shape) for view in views],
        "labels_loaded": False,
        "canonical_row_mappings_used": False,
        "optimizer_steps": 0,
        "training_epochs": 0,
        "control_reproduction_checks": control_verification,
        "control_initial_checkpoint_available": False,
        "control_parameter_verification": "The original instrumented run retained only its final post-epoch checkpoint. Exact initial parameter comparison is unavailable; both variants are reconstructed from the same config/seed, and all non-center model parameters are bitwise equal between variants.",
        "mapped_space_choice": "Use the four pre-center-initialization common mapped representations h_v = mapping(z_v); preserve the existing row normalization, spherical assignments, 10 iterations, seeded initialization, and empty-cluster replacement by calling the existing initialize_spherical_kmeans method.",
        "center_representation_scale_note": "Mapped representations are not row-normalized by model.forward. The existing spherical initializer row-normalizes them, just as it normalizes encoder latents in the control. Raw per-view norms are recorded so this scale change is visible.",
        "same_noncenter_network_parameters_bitwise": bool(shared_noncenter_parameters_identical),
        "masses_uniform_in_both_variants": True,
        "reference_selection_changed": control_reference != mapped_reference,
        "control_reference_view_index": control_reference,
        "mapped_reference_view_index": mapped_reference,
        "fixed_reference_view_index": fixed_reference,
        "fixed_reference_choice": "Use the existing control's automatically selected reference (view 1) for both C variants, chosen before interpreting mapped-space results.",
        "fixed_reference_contract_note": "C is an explicit diagnostic counterfactual. It overrides the production inference rule that selects the minimum-transport-cost reference. All other fusion, pair-plan, normalization, weighting, and fallback settings are kept identical. Standard A/B results still use the unmodified production inference function.",
        "fixed_reference_matches_identical_settings": True,
        "fixed_reference_control_path_reproduction": {
            "predictions_bitwise_equal": bool(fixed_path_matches_control),
            "fused_embedding_max_abs_delta": fixed_path_embedding_max_abs_delta,
            "tolerance": COMPARISON_ATOL,
        },
        "paper_fidelity_note": reference_metadata.get("paper_fidelity_note"),
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "diagnostics.json").write_text(json.dumps({
        "A_control_automatic_reference": control_report,
        "B_mapped_automatic_reference": mapped_report,
        "C1_control_fixed_reference": control_fixed_report,
        "C2_mapped_fixed_reference": mapped_fixed_report,
    }, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    for variant, arrays in (
        ("control", control_arrays), ("mapped_space", mapped_arrays),
        ("control_fixed_reference", control_fixed_arrays),
        ("mapped_fixed_reference", mapped_fixed_arrays),
    ):
        np.save(destination / f"{variant}_centers.npy", arrays["centers"], allow_pickle=False)
        np.save(destination / f"{variant}_fused_embeddings.npy", arrays["fused_embeddings"], allow_pickle=False)
        np.save(destination / f"{variant}_predictions.npy", arrays["predictions"], allow_pickle=False)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cicids-root", type=Path, default=DEFAULT_CICIDS_ROOT)
    parser.add_argument("--reference-diagnostic", type=Path, default=DEFAULT_REFERENCE_DIAGNOSTIC)
    args = parser.parse_args()
    print(run(args.config, args.cicids_root, args.reference_diagnostic))


if __name__ == "__main__":
    main()
