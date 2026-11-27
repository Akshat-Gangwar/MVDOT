"""Reference-selected, sparse pairwise inference for four MvDOT views."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import torch

from matching.four_view_matching import SparsePairPlan, solve_sparse_pair_matching


@dataclass
class FourViewInferenceResult:
    predictions: torch.Tensor
    fused_embeddings: torch.Tensor
    reference_view: int
    transport_costs: tuple[float, ...]
    view_weights: torch.Tensor
    matching_diagnostics: list[dict]


def _inverse_cost_weights(transport_costs: Sequence[float]) -> torch.Tensor:
    costs = torch.as_tensor(transport_costs, dtype=torch.float64)
    inverse = (costs + 1e-8).reciprocal()
    weights = inverse / inverse.sum().clamp_min(1e-12)
    return weights.to(dtype=torch.float32)


def realign_pair_embeddings(
    other_embeddings: torch.Tensor,
    plan: SparsePairPlan,
    *,
    reference_is_left: bool,
    unaligned_count: int,
) -> torch.Tensor:
    """Map the other view into reference row order with conditional plan weights.

    Embeddings share the model's common-space dimension D. The sparse plan is
    oriented left rows by right columns. Row-conditionals are used when the
    reference is left; column-conditionals are used when it is right.
    """
    if other_embeddings.ndim != 2 or other_embeddings.shape[0] != unaligned_count:
        raise ValueError("other_embeddings must be [unaligned_samples, common_dim]")
    reference_indices = plan.left_indices if reference_is_left else plan.right_indices
    other_indices = plan.right_indices if reference_is_left else plan.left_indices
    conditional = plan.left_conditional if reference_is_left else plan.right_conditional
    if other_indices.numel() and int(other_indices.max()) >= other_embeddings.shape[0]:
        raise ValueError("Sparse plan index exceeds the unaligned embedding rows")
    aligned = other_embeddings.new_zeros((unaligned_count, other_embeddings.shape[1]))
    aligned.index_add_(0, reference_indices, conditional.unsqueeze(1) * other_embeddings[other_indices])
    return aligned


@torch.no_grad()
def predict_four_view(
    model,
    views: Sequence[torch.Tensor],
    aligned_mask: torch.Tensor,
    *,
    transport_epsilon: float = 0.1,
    transport_iterations: int = 200,
    matching_epsilon: float = 0.1,
    matching_iterations: int = 200,
    marginal_tolerance: float = 1e-4,
    graph_neighbors: int = 10,
    check_every: int = 10,
    chunk_size: int = 512,
    fallback_seed: int = 1729,
) -> FourViewInferenceResult:
    """Infer predictions without labels or hidden row mappings.

    The reference is the view with minimum total per-view sample-to-barycenter
    transport cost, matching the reference evaluator. Inference solves only
    its three incident pair plans. All embeddings are in the model's shared
    D-dimensional common space; anchor rows are directly same-position fused,
    and unaligned rows are realigned by sparse row/column-conditional plans.
    View weights are normalized reciprocal transport costs. No L2
    normalization is added before the weighted arithmetic mean, consistent
    with the reference evaluator's common-space fusion.
    """
    if len(views) != 4 or model.num_views != 4:
        raise ValueError("Four views and a four-view model are required")
    n = views[0].shape[0]
    if n < 1 or aligned_mask.dtype != torch.bool or aligned_mask.shape != (n,):
        raise ValueError("aligned_mask must be a Boolean vector with one entry per sample")
    if any(view.ndim != 2 or view.shape[0] != n for view in views):
        raise ValueError("All views must be matrices with the same sample count")
    device = views[0].device
    if aligned_mask.device != device or any(view.device != device for view in views):
        raise ValueError("Views and aligned_mask must be on the same device")

    was_training = model.training
    model.eval()
    try:
        outputs = model(views)
        common = outputs["common"]
        if len(common) != 4 or any(h.ndim != 2 or h.shape[0] != n for h in common):
            raise ValueError("Model must return four [samples, common_dim] embeddings")
        common_dim = common[0].shape[1]
        if any(h.shape[1] != common_dim for h in common):
            raise ValueError("All views must map to the same common embedding dimension")
        plans = model.compute_transport_plans(
            outputs["costs"], epsilon=transport_epsilon, iterations=transport_iterations
        )
        transport_costs = tuple(
            float((plan * cost).sum().item()) for plan, cost in zip(plans, outputs["costs"])
        )
        reference = min(range(4), key=lambda index: transport_costs[index])
        view_weights = _inverse_cost_weights(transport_costs).to(device=device)

        aligned_positions = torch.nonzero(aligned_mask, as_tuple=False).flatten()
        unaligned_positions = torch.nonzero(~aligned_mask, as_tuple=False).flatten()
        fused = torch.zeros_like(common[reference])
        for view_index in range(4):
            if aligned_positions.numel():
                fused[aligned_positions] += view_weights[view_index] * common[view_index][aligned_positions]

        diagnostics: list[dict] = []
        unaligned_count = int(unaligned_positions.numel())
        active_views = {reference}
        if unaligned_count >= 2:
            # The reference is already in the target row order and must be
            # included in the fused unaligned representation as well.
            fused[unaligned_positions] += (
                view_weights[reference] * common[reference][unaligned_positions]
            )
            for other_index in range(4):
                if other_index == reference:
                    continue
                left_index, right_index = sorted((reference, other_index))
                pair_started = time.perf_counter()
                try:
                    pair_plan = solve_sparse_pair_matching(
                        outputs["posteriors"][left_index].index_select(0, unaligned_positions),
                        outputs["posteriors"][right_index].index_select(0, unaligned_positions),
                        outputs["anchor_affinities"][left_index].index_select(0, unaligned_positions),
                        outputs["anchor_affinities"][right_index].index_select(0, unaligned_positions),
                        graph_neighbors=graph_neighbors,
                        matching_epsilon=matching_epsilon,
                        sinkhorn_iterations=matching_iterations,
                        marginal_tolerance=marginal_tolerance,
                        check_every=check_every,
                        chunk_size=chunk_size,
                        fallback_seed=fallback_seed,
                    )
                    is_left = reference == left_index
                    target_aligned = realign_pair_embeddings(
                        common[other_index][unaligned_positions], pair_plan,
                        reference_is_left=is_left, unaligned_count=unaligned_count,
                    )
                    fused[unaligned_positions] += view_weights[other_index] * target_aligned
                    active_views.add(other_index)
                    diagnostics.append({
                        "pair": (left_index, right_index),
                        "reference_view": reference,
                        "candidate_edge_count": pair_plan.diagnostics["candidate_edge_count"],
                        "feasible": pair_plan.diagnostics["feasible"],
                        "converged": pair_plan.diagnostics["converged"],
                        "iterations": pair_plan.diagnostics["iterations"],
                        "row_marginal_residual": pair_plan.diagnostics["row_marginal_residual"],
                        "column_marginal_residual": pair_plan.diagnostics["column_marginal_residual"],
                        "runtime_seconds": float(time.perf_counter() - pair_started),
                        "reason": "realigned",
                    })
                except (ValueError, RuntimeError) as exc:
                    diagnostics.append({
                        "pair": (left_index, right_index),
                        "reference_view": reference,
                        "candidate_edge_count": 0,
                        "feasible": False,
                        "converged": False,
                        "iterations": 0,
                        "row_marginal_residual": 0.0,
                        "column_marginal_residual": 0.0,
                        "runtime_seconds": float(time.perf_counter() - pair_started),
                        "reason": f"matching failed: {type(exc).__name__}: {exc}",
                    })
        else:
            if unaligned_count:
                fused[unaligned_positions] += (
                    view_weights[reference] * common[reference][unaligned_positions]
                )
            diagnostics = [
                {
                    "pair": tuple(sorted((reference, other_index))),
                    "reference_view": reference,
                    "candidate_edge_count": 0,
                    "feasible": False,
                    "converged": False,
                    "iterations": 0,
                    "row_marginal_residual": 0.0,
                    "column_marginal_residual": 0.0,
                    "runtime_seconds": 0.0,
                    "reason": "fewer than two unaligned samples; reference view used alone",
                }
                for other_index in range(4) if other_index != reference
            ]

        # If an incident plan could not be built, use the reference embedding
        # alone on unaligned rows. For successful plans all four weights sum to 1.
        if unaligned_count:
            denominator = sum(float(view_weights[index].item()) for index in active_views)
            fused[unaligned_positions] /= max(denominator, 1e-12)
        if not torch.isfinite(fused).all():
            raise RuntimeError("Fused embeddings contain non-finite values")
        predictions = torch.cdist(fused, model.centers).argmin(dim=1)
        return FourViewInferenceResult(
            predictions=predictions,
            fused_embeddings=fused,
            reference_view=reference,
            transport_costs=transport_costs,
            view_weights=view_weights,
            matching_diagnostics=diagnostics,
        )
    finally:
        model.train(was_training)


__all__ = ("FourViewInferenceResult", "predict_four_view", "realign_pair_embeddings")
