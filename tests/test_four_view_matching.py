import inspect
from itertools import combinations

import pytest
import torch

import matching.four_view_matching as matching
from matching.four_view_matching import (
    all_unordered_view_pairs,
    four_view_matching_loss,
    solve_sparse_pair_matching,
)
from models.four_view_mvdot import FourViewMvDOT


def _posterior_and_affinity(n=8, k=4, seed=4):
    generator = torch.Generator().manual_seed(seed)
    q = [torch.softmax(torch.randn(n, k, generator=generator), dim=1).requires_grad_() for _ in range(4)]
    g = [torch.softmax(torch.randn(n, k, generator=generator), dim=1) for _ in range(4)]
    return q, g


def test_all_six_unordered_pairs_generated_once():
    pairs = all_unordered_view_pairs(4)
    assert pairs == tuple(combinations(range(4), 2))
    assert len(pairs) == len(set(pairs)) == 6


def test_aligned_anchors_are_removed_before_pair_candidate_construction(monkeypatch):
    q, g = _posterior_and_affinity(n=9)
    mask = torch.tensor([True, False, True, False, False, True, False, False, False])
    seen = []
    original = matching.solve_sparse_pair_matching

    def capture(left, right, affinity_left, affinity_right, **kwargs):
        seen.append((left.shape[0], right.shape[0]))
        return original(left, right, affinity_left, affinity_right, **kwargs)

    monkeypatch.setattr(matching, "solve_sparse_pair_matching", capture)
    loss, diagnostics = four_view_matching_loss(q, g, mask, graph_neighbors=2, sinkhorn_iterations=60)
    assert torch.isfinite(loss)
    assert len(seen) == 6 and set(seen) == {(6, 6)}
    assert all(item["unaligned_sample_count"] == 6 for item in diagnostics)


def test_unaligned_equal_row_number_has_no_ground_truth_prior():
    n = 7
    permutation = torch.tensor([1, 2, 3, 4, 5, 6, 0])
    left = torch.eye(n)
    right = torch.eye(n)[permutation]
    plan = solve_sparse_pair_matching(
        left, right, left, right, graph_neighbors=1, matching_epsilon=0.01,
        sinkhorn_iterations=400, marginal_tolerance=1e-5, check_every=5,
    )
    edge_to_mass = {(int(i), int(j)): float(m) for i, j, m in zip(
        plan.left_indices, plan.right_indices, plan.mass
    )}
    # Row 0 carries cluster 0; in right view cluster 0 occurs at row 6.
    assert edge_to_mass.get((0, 6), 0.0) > edge_to_mass.get((0, 0), 0.0)
    assert edge_to_mass.get((0, 0), 0.0) == 0.0


def test_pair_weights_normalize_to_one_and_zero_cases_are_safe():
    q, g = _posterior_and_affinity(n=6)
    mask = torch.zeros(6, dtype=torch.bool)
    loss, diagnostics = four_view_matching_loss(q, g, mask, graph_neighbors=2, sinkhorn_iterations=40)
    assert torch.isfinite(loss)
    assert sum(item["normalized_pair_weight"] for item in diagnostics) == pytest.approx(1.0)

    zero_loss, zero_diag = four_view_matching_loss(
        q, g, mask, pair_coefficients={pair: 0.0 for pair in all_unordered_view_pairs()},
    )
    assert zero_loss.item() == 0.0
    assert all(item["reason"] == "zero pair coefficient" for item in zero_diag)
    assert all(item["normalized_pair_weight"] == 0.0 for item in zero_diag)

    all_aligned_loss, all_aligned_diag = four_view_matching_loss(
        q, g, torch.ones(6, dtype=torch.bool),
    )
    assert all_aligned_loss.item() == 0.0
    assert all(item["reason"] == "fewer than two unaligned samples" for item in all_aligned_diag)


def test_sparse_pair_solver_marginals_convergence_and_diagnostics():
    q, g = _posterior_and_affinity(n=11)
    plan = solve_sparse_pair_matching(
        q[0].detach(), q[1].detach(), g[0], g[1], graph_neighbors=2,
        matching_epsilon=0.2, sinkhorn_iterations=500, marginal_tolerance=2e-4,
    )
    rows = torch.zeros(11).scatter_add_(0, plan.left_indices, plan.mass)
    cols = torch.zeros(11).scatter_add_(0, plan.right_indices, plan.mass)
    assert plan.diagnostics["candidate_edge_count"] < 11 * 11
    assert plan.diagnostics["feasible"] and plan.diagnostics["converged"]
    assert torch.allclose(rows, torch.full((11,), 1 / 11), atol=2e-4)
    assert torch.allclose(cols, torch.full((11,), 1 / 11), atol=2e-4)
    assert plan.diagnostics["row_marginal_residual"] < 2e-4
    assert plan.diagnostics["column_marginal_residual"] < 2e-4
    assert plan.diagnostics["runtime_seconds"] >= 0


def test_matching_loss_is_finite_and_gradients_reach_all_view_encoders_and_mapping():
    torch.manual_seed(23)
    model = FourViewMvDOT((7, 16, 14, 23), num_clusters=4, latent_dim=6, hidden_dims=(10, 8))
    views = [torch.randn(8, dim) for dim in model.input_dims]
    outputs = model(views)
    loss, diagnostics = four_view_matching_loss(
        outputs["posteriors"], outputs["anchor_affinities"], torch.zeros(8, dtype=torch.bool),
        graph_neighbors=2, matching_epsilon=0.2, sinkhorn_iterations=40,
    )
    assert torch.isfinite(loss) and len(diagnostics) == 6
    loss.backward()
    assert model.mapping.weight.grad is not None and torch.isfinite(model.mapping.weight.grad).all()
    for autoencoder in model.autoencoders:
        grad = autoencoder.encoder[0].weight.grad
        assert grad is not None and torch.isfinite(grad).all()


def test_training_matching_api_has_no_label_or_hidden_mapping_inputs():
    parameters = set(inspect.signature(four_view_matching_loss).parameters)
    assert not any("label" in name.lower() or "id" in name.lower() or "mapping" in name.lower()
                   for name in parameters)
    q, g = _posterior_and_affinity()
    _, diagnostics = four_view_matching_loss(q, g, torch.zeros(8, dtype=torch.bool),
                                             graph_neighbors=1, sinkhorn_iterations=20)
    assert all(not any(token in key.lower() for token in ("label", "sample_id", "mapping"))
               for item in diagnostics for key in item)
