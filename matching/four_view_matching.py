"""Sequential sparse all-pairs matching for the four-view MvDOT adapter.

This module follows the reference implementation's sparse candidate and cost
approximations while keeping candidate plans sparse and detached. The loss is
computed from live posterior overlap, so gradients reach model parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import time
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.sparse import csr_matrix, bmat
from scipy.sparse.csgraph import connected_components

from ot.paper_sinkhorn import sparse_sinkhorn


@dataclass
class SparsePairPlan:
    """Sparse coupling and row/column conditional weights for one view pair."""

    left_indices: torch.Tensor
    right_indices: torch.Tensor
    mass: torch.Tensor
    left_conditional: torch.Tensor
    right_conditional: torch.Tensor
    diagnostics: dict


def all_unordered_view_pairs(view_count: int = 4) -> tuple[tuple[int, int], ...]:
    if view_count < 2:
        raise ValueError("At least two views are required")
    return tuple(combinations(range(view_count), 2))


def _topk_affinity_edges(
    left: torch.Tensor,
    right: torch.Tensor,
    neighbors: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Union forward/reverse top-k by G_left @ G_right.T without N-by-N storage."""
    n = left.shape[0]
    k = min(max(1, int(neighbors)), n)
    right_t = right.T.contiguous()
    left_t = left.T.contiguous()
    pieces: list[np.ndarray] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        scores = left[start:end] @ right_t
        indices = scores.topk(k, dim=1, largest=True, sorted=False).indices
        row_ids = torch.arange(start, end, device=left.device).unsqueeze(1).expand_as(indices)
        pieces.append((row_ids * n + indices).reshape(-1).cpu().numpy().astype(np.int64, copy=False))
        del scores, indices, row_ids

        reverse_scores = right[start:end] @ left_t
        reverse_indices = reverse_scores.topk(k, dim=1, largest=True, sorted=False).indices
        reverse_cols = torch.arange(start, end, device=left.device).unsqueeze(1).expand_as(reverse_indices)
        reverse_keys = reverse_indices * n + reverse_cols
        pieces.append(reverse_keys.reshape(-1).cpu().numpy().astype(np.int64, copy=False))
        del reverse_scores, reverse_indices, reverse_cols, reverse_keys
    keys = np.unique(np.concatenate(pieces))
    return keys // n, keys % n


def _fallback_derangement_edges(
    n: int, permutations: int = 4, seed: int = 1729
) -> tuple[np.ndarray, np.ndarray]:
    """Four seed-controlled perfect derangements, matching the reference choice."""
    if n < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed + n)
    base = np.arange(n, dtype=np.int64)
    cols = []
    for _ in range(permutations):
        candidate = rng.permutation(n)
        attempts = 0
        while np.any(candidate == base) and attempts < 100:
            candidate = rng.permutation(n)
            attempts += 1
        if np.any(candidate == base):
            candidate = np.roll(base, 1)
        cols.append(candidate.astype(np.int64, copy=False))
    return np.tile(base, permutations), np.concatenate(cols)


def _candidate_support(
    affinity_left: torch.Tensor,
    affinity_right: torch.Tensor,
    graph_neighbors: int,
    chunk_size: int,
    fallback_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n = affinity_left.shape[0]
    graph_rows, graph_cols = _topk_affinity_edges(
        affinity_left, affinity_right, graph_neighbors, chunk_size
    )
    graph_keys = np.sort(graph_rows.astype(np.int64) * n + graph_cols)
    graph = csr_matrix(
        (np.ones(graph_rows.size, dtype=np.uint8), (graph_rows, graph_cols)),
        shape=(n, n), dtype=np.uint8,
    )
    adjacency = bmat([[None, graph], [graph.T, None]], format="csr", dtype=np.uint8)
    _, component_ids = connected_components(adjacency, directed=False, return_labels=True)

    fallback_rows, fallback_cols = _fallback_derangement_edges(n, seed=fallback_seed)
    fallback_keys = fallback_rows * n + fallback_cols
    candidate_keys = np.unique(np.concatenate([graph_keys, fallback_keys]))
    rows_np, cols_np = candidate_keys // n, candidate_keys % n
    positions = np.searchsorted(graph_keys, candidate_keys)
    direct = positions < graph_keys.size
    safe_positions = np.minimum(positions, max(graph_keys.size - 1, 0))
    if graph_keys.size:
        direct &= graph_keys[safe_positions] == candidate_keys
    else:
        direct[:] = False
    same_component = component_ids[rows_np] == component_ids[n + cols_np]

    # Preserve the reference's hop proxy: direct edges are one hop, fallback
    # edges within a component use three hops, and disconnected edges use max.
    hop_proxy = np.full(candidate_keys.shape, np.inf, dtype=np.float32)
    hop_proxy[direct] = 1.0
    hop_proxy[(~direct) & same_component] = 3.0
    topology = np.ones_like(hop_proxy)
    finite = np.isfinite(hop_proxy)
    topology[finite] = 1.0 / (1.0 + np.exp(-hop_proxy[finite]))

    # Fallback edges contain complete perfect matchings, proving feasibility
    # for uniform row/column marginals. Check coverage as a defensive assertion.
    rows_degree = np.bincount(rows_np, minlength=n)
    cols_degree = np.bincount(cols_np, minlength=n)
    feasible = bool(np.all(rows_degree > 0) and np.all(cols_degree > 0))
    return rows_np, cols_np, topology, direct, same_component, int(feasible)


def _segment_logsumexp(values: torch.Tensor, segment_ids: torch.Tensor, count: int) -> torch.Tensor:
    maxima = torch.full((count,), -torch.inf, dtype=values.dtype, device=values.device)
    maxima.scatter_reduce_(0, segment_ids, values, reduce="amax", include_self=True)
    totals = torch.zeros(count, dtype=values.dtype, device=values.device)
    totals.scatter_add_(0, segment_ids, torch.exp(values - maxima.index_select(0, segment_ids)))
    return maxima + totals.clamp_min(torch.finfo(values.dtype).tiny).log()


def _sparse_sinkhorn_with_diagnostics(
    edge_cost: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    n: int,
    epsilon: float,
    max_iterations: int,
    tolerance: float,
    check_every: int,
) -> tuple[torch.Tensor, dict]:
    """Log-domain sparse Sinkhorn with residual-based convergence reporting."""
    if not torch.is_floating_point(edge_cost) or not torch.isfinite(edge_cost).all():
        raise ValueError("Sparse edge costs must be finite floating point values")
    if epsilon <= 0 or max_iterations < 1 or tolerance <= 0 or check_every < 1:
        raise ValueError("Invalid sparse Sinkhorn settings")
    source = torch.full((n,), 1.0 / n, dtype=edge_cost.dtype, device=edge_cost.device)
    target = source.clone()
    log_kernel = -edge_cost / epsilon
    log_source = source.log()
    log_target = target.log()
    log_u = torch.zeros_like(log_source)
    log_v = torch.zeros_like(log_target)
    row_error = col_error = float("inf")
    plan = torch.zeros_like(edge_cost)
    iterations_used = 0

    for iteration in range(1, max_iterations + 1):
        log_u = log_source - _segment_logsumexp(
            log_kernel + log_v.index_select(0, cols), rows, n
        )
        log_v = log_target - _segment_logsumexp(
            log_kernel + log_u.index_select(0, rows), cols, n
        )
        iterations_used = iteration
        if iteration % check_every == 0 or iteration == max_iterations:
            plan = torch.exp(log_kernel + log_u.index_select(0, rows) + log_v.index_select(0, cols))
            row_mass = torch.zeros_like(source).scatter_add_(0, rows, plan)
            col_mass = torch.zeros_like(target).scatter_add_(0, cols, plan)
            row_error = (row_mass - source).abs().max().item()
            col_error = (col_mass - target).abs().max().item()
            if max(row_error, col_error) <= tolerance:
                break

    return plan, {
        "iterations": iterations_used,
        "converged": bool(max(row_error, col_error) <= tolerance),
        "row_marginal_residual": float(row_error),
        "column_marginal_residual": float(col_error),
    }


def solve_sparse_pair_matching(
    posterior_left: torch.Tensor,
    posterior_right: torch.Tensor,
    affinity_left: torch.Tensor,
    affinity_right: torch.Tensor,
    *,
    graph_neighbors: int = 10,
    matching_epsilon: float = 0.1,
    sinkhorn_iterations: int = 200,
    marginal_tolerance: float = 1e-4,
    check_every: int = 10,
    chunk_size: int = 512,
    fallback_seed: int = 1729,
) -> SparsePairPlan:
    """Build and solve one sparse pair plan; no positions or IDs are inputs.

    Equal row-number edges can occur only if feature-affinity top-k scoring
    proposes them. They receive no diagonal prior or special treatment.
    """
    inputs = (posterior_left, posterior_right, affinity_left, affinity_right)
    if any(value.ndim != 2 for value in inputs):
        raise ValueError("Posteriors and affinities must all be matrices")
    n = posterior_left.shape[0]
    if n < 2:
        raise ValueError("Sparse matching requires at least two unaligned samples")
    if any(value.shape != posterior_left.shape for value in inputs):
        raise ValueError("Pair posterior/affinity matrices must have equal [samples, clusters] shapes")
    if any(value.device != posterior_left.device for value in inputs):
        raise ValueError("All pair tensors must use the same device")
    if any(not torch.isfinite(value).all() for value in inputs):
        raise ValueError("Pair posterior/affinity inputs must be finite")
    if graph_neighbors < 1 or chunk_size < 1:
        raise ValueError("graph_neighbors and chunk_size must be positive")

    started = time.perf_counter()
    with torch.no_grad():
        rows_np, cols_np, topology_np, direct_np, same_component_np, feasible_int = _candidate_support(
            affinity_left.detach(), affinity_right.detach(), graph_neighbors,
            chunk_size, fallback_seed,
        )
        rows = torch.as_tensor(rows_np, dtype=torch.long, device=posterior_left.device)
        cols = torch.as_tensor(cols_np, dtype=torch.long, device=posterior_left.device)
        topology = torch.as_tensor(topology_np, dtype=posterior_left.dtype, device=posterior_left.device)
        overlap_parts = []
        for start in range(0, rows.numel(), 131072):
            end = min(start + 131072, rows.numel())
            overlap_parts.append(
                (posterior_left.detach()[rows[start:end]] * posterior_right.detach()[cols[start:end]]).sum(dim=1)
            )
        overlap_detached = torch.cat(overlap_parts).clamp(0.0, 1.0)
        edge_cost = (1.0 - overlap_detached) * topology
        if not feasible_int:
            raise RuntimeError("Sparse candidate support does not cover every row and column")
        mass, solver = _sparse_sinkhorn_with_diagnostics(
            edge_cost, rows, cols, n, matching_epsilon, sinkhorn_iterations,
            marginal_tolerance, check_every,
        )
        row_mass = torch.zeros(n, dtype=mass.dtype, device=mass.device).scatter_add_(0, rows, mass)
        col_mass = torch.zeros(n, dtype=mass.dtype, device=mass.device).scatter_add_(0, cols, mass)
        left_conditional = mass / row_mass[rows].clamp_min(torch.finfo(mass.dtype).tiny)
        right_conditional = mass / col_mass[cols].clamp_min(torch.finfo(mass.dtype).tiny)

    diagnostics = {
        "candidate_edge_count": int(rows.numel()),
        "feasible": bool(feasible_int),
        "converged": solver["converged"],
        "iterations": solver["iterations"],
        "row_marginal_residual": solver["row_marginal_residual"],
        "column_marginal_residual": solver["column_marginal_residual"],
        "direct_edge_fraction": float(direct_np.mean()) if direct_np.size else 0.0,
        "same_component_fraction": float(same_component_np.mean()) if same_component_np.size else 0.0,
        "fallback_edge_count": int(np.unique(_fallback_derangement_edges(n, seed=fallback_seed)[0] * n + _fallback_derangement_edges(n, seed=fallback_seed)[1]).size),
        "runtime_seconds": float(time.perf_counter() - started),
    }
    return SparsePairPlan(rows, cols, mass, left_conditional, right_conditional, diagnostics)


def _normalized_pair_coefficients(
    view_count: int,
    eligible_pairs: Sequence[tuple[int, int]],
    view_reliability: Sequence[float] | torch.Tensor | None,
    pair_coefficients: Mapping[tuple[int, int], float] | None,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    pairs = all_unordered_view_pairs(view_count)
    if pair_coefficients is not None:
        raw = {pair: float(pair_coefficients.get(pair, 0.0)) for pair in pairs}
    else:
        if view_reliability is None:
            reliability = np.full(view_count, 1.0 / view_count, dtype=np.float64)
        else:
            reliability = np.asarray(
                view_reliability.detach().cpu() if torch.is_tensor(view_reliability) else view_reliability,
                dtype=np.float64,
            )
            if reliability.shape != (view_count,) or not np.isfinite(reliability).all() or np.any(reliability < 0):
                raise ValueError("view_reliability must be a finite nonnegative vector with one entry per view")
            total = reliability.sum()
            if total > 0:
                reliability = reliability / total
        raw = {pair: float(2.0 * reliability[pair[0]] * reliability[pair[1]]) for pair in pairs}

    if any(not np.isfinite(value) or value < 0 for value in raw.values()):
        raise ValueError("Pair coefficients must be finite and nonnegative")
    eligible_set = set(eligible_pairs)
    positive_sum = sum(value for pair, value in raw.items() if pair in eligible_set and value > 0)
    normalized = {
        pair: (raw[pair] / positive_sum if pair in eligible_set and raw[pair] > 0 and positive_sum > 0 else 0.0)
        for pair in pairs
    }
    return raw, normalized


def four_view_matching_loss(
    posteriors: Sequence[torch.Tensor],
    affinities: Sequence[torch.Tensor],
    aligned_mask: torch.Tensor,
    *,
    view_reliability: Sequence[float] | torch.Tensor | None = None,
    pair_coefficients: Mapping[tuple[int, int], float] | None = None,
    graph_neighbors: int = 10,
    matching_epsilon: float = 0.1,
    sinkhorn_iterations: int = 200,
    marginal_tolerance: float = 1e-4,
    check_every: int = 10,
    chunk_size: int = 512,
    fallback_seed: int = 1729,
    log_epsilon: float = 1e-8,
) -> tuple[torch.Tensor, list[dict]]:
    """All-six-pair matching loss, solving and discarding each sparse plan.

    Plans and candidate support are computed from detached values. The loss
    uses live posteriors, so gradients reach every participating view. Aligned
    rows are removed before candidate construction. Pair coefficients default
    to the reference's ``2 * reliability_i * reliability_j`` form and are
    normalized over positive-coefficient eligible pairs. An eligible pair has
    at least two unaligned observations. Zero-weight/ineligible pairs are
    reported and skipped; if no positive eligible weight exists, loss is zero.
    A support/solver failure contributes zero without redistributing its
    already-normalized coefficient; diagnostics expose the failure.
    """
    if len(posteriors) != 4 or len(affinities) != 4:
        raise ValueError("four posteriors and four affinities are required")
    batch_size = posteriors[0].shape[0]
    if aligned_mask.dtype != torch.bool or aligned_mask.shape != (batch_size,):
        raise ValueError("aligned_mask must be a Boolean vector with one entry per sample")
    device = posteriors[0].device
    if aligned_mask.device != device:
        aligned_mask = aligned_mask.to(device=device)
    if any(q.ndim != 2 or q.shape[0] != batch_size or q.device != device for q in posteriors):
        raise ValueError("All posterior matrices must have equal row count and share a device")
    if any(g.shape != posteriors[i].shape or g.device != device for i, g in enumerate(affinities)):
        raise ValueError("Each affinity must match its posterior shape and device")
    if any(not torch.isfinite(q).all() for q in posteriors) or any(
        not torch.isfinite(g).all() for g in affinities
    ):
        raise ValueError("Posteriors and affinities must be finite")

    unaligned_positions = torch.nonzero(~aligned_mask, as_tuple=False).flatten()
    unaligned_count = int(unaligned_positions.numel())
    data_eligible = [pair for pair in all_unordered_view_pairs(4) if unaligned_count >= 2]
    raw_coefficients, normalized = _normalized_pair_coefficients(
        4, data_eligible, view_reliability, pair_coefficients
    )
    total_loss = posteriors[0].new_zeros(())
    diagnostics: list[dict] = []
    for left_index, right_index in all_unordered_view_pairs(4):
        pair = (left_index, right_index)
        coefficient = raw_coefficients[pair]
        pair_weight = normalized[pair]
        item = {
            "pair": pair,
            "unaligned_sample_count": unaligned_count,
            "pair_coefficient": coefficient,
            "normalized_pair_weight": pair_weight,
            "eligible": pair in data_eligible and coefficient > 0,
            "candidate_edge_count": 0,
            "feasible": False,
            "converged": False,
            "iterations": 0,
            "row_marginal_residual": 0.0,
            "column_marginal_residual": 0.0,
            "loss_contribution": 0.0,
            "runtime_seconds": 0.0,
            "reason": "",
        }
        if unaligned_count < 2:
            item["reason"] = "fewer than two unaligned samples"
        elif coefficient == 0:
            item["reason"] = "zero pair coefficient"
        else:
            started = time.perf_counter()
            try:
                plan = solve_sparse_pair_matching(
                    posteriors[left_index].index_select(0, unaligned_positions),
                    posteriors[right_index].index_select(0, unaligned_positions),
                    affinities[left_index].index_select(0, unaligned_positions),
                    affinities[right_index].index_select(0, unaligned_positions),
                    graph_neighbors=graph_neighbors,
                    matching_epsilon=matching_epsilon,
                    sinkhorn_iterations=sinkhorn_iterations,
                    marginal_tolerance=marginal_tolerance,
                    check_every=check_every,
                    chunk_size=chunk_size,
                    fallback_seed=fallback_seed,
                )
                overlap = (
                    posteriors[left_index][unaligned_positions[plan.left_indices]]
                    * posteriors[right_index][unaligned_positions[plan.right_indices]]
                ).sum(dim=1).clamp(0.0, 1.0)
                unweighted_loss = -(
                    plan.mass.detach() * overlap.clamp_min(log_epsilon).log()
                ).sum() * (unaligned_count / max(batch_size, 1))
                contribution = pair_weight * unweighted_loss
                total_loss = total_loss + contribution
                item.update(plan.diagnostics)
                item["eligible"] = True
                item["loss_contribution"] = float(contribution.detach().item())
                item["reason"] = "matched"
            except (ValueError, RuntimeError) as exc:
                item["reason"] = f"matching failed: {type(exc).__name__}: {exc}"
            item["runtime_seconds"] = float(time.perf_counter() - started)
        diagnostics.append(item)
    return total_loss, diagnostics


__all__ = (
    "SparsePairPlan",
    "all_unordered_view_pairs",
    "four_view_matching_loss",
    "solve_sparse_pair_matching",
)
