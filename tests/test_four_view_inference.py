from dataclasses import fields
import inspect

import torch

from evaluation.four_view_inference import predict_four_view, realign_pair_embeddings
from matching.four_view_matching import SparsePairPlan
from models.four_view_mvdot import FourViewMvDOT


def _model():
    return FourViewMvDOT((7, 16, 14, 23), num_clusters=4, latent_dim=6, hidden_dims=(10, 8))


def test_reference_selected_inference_fuses_all_four_views():
    torch.manual_seed(42)
    model = _model()
    views = [torch.randn(9, dim) for dim in model.input_dims]
    mask = torch.tensor([True, True, False, False, False, False, False, False, False])
    result = predict_four_view(
        model, views, mask, transport_iterations=250, matching_iterations=400,
        marginal_tolerance=1e-3, graph_neighbors=2,
    )
    with torch.no_grad():
        output = model(views)
        plans = model.compute_transport_plans(output["costs"], iterations=250)
        expected_costs = [(p * c).sum().item() for p, c in zip(plans, output["costs"])]
    assert result.reference_view == min(range(4), key=expected_costs.__getitem__)
    assert result.fused_embeddings.shape == (9, 6)
    assert result.predictions.shape == (9,)
    assert len(result.matching_diagnostics) == 3
    assert len({tuple(item["pair"]) for item in result.matching_diagnostics}) == 3
    assert all(result.reference_view in item["pair"] for item in result.matching_diagnostics)
    assert torch.isfinite(result.fused_embeddings).all()
    assert torch.isfinite(result.view_weights).all()
    assert torch.allclose(result.view_weights.sum(), torch.tensor(1.0), atol=1e-6)


def test_sparse_plan_realigns_using_row_or_column_conditional_weights():
    plan = SparsePairPlan(
        left_indices=torch.tensor([0, 0, 1, 1]),
        right_indices=torch.tensor([0, 1, 1, 2]),
        mass=torch.tensor([0.2, 0.3, 0.1, 0.4]),
        left_conditional=torch.tensor([0.4, 0.6, 0.2, 0.8]),
        right_conditional=torch.tensor([1.0, 0.75, 0.25, 1.0]),
        diagnostics={},
    )
    other = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    left_reference = realign_pair_embeddings(other, plan, reference_is_left=True, unaligned_count=3)
    right_reference = realign_pair_embeddings(other, plan, reference_is_left=False, unaligned_count=3)
    assert torch.allclose(left_reference[0], torch.tensor([0.4, 0.6]))
    assert torch.allclose(left_reference[1], torch.tensor([1.6, 1.8]))
    assert right_reference.shape == (3, 2)
    assert torch.isfinite(right_reference).all()


def test_inference_result_and_api_exclude_labels_and_hidden_ids():
    parameters = set(inspect.signature(predict_four_view).parameters)
    assert not any(token in name.lower() for name in parameters
                   for token in ("label", "sample_id", "mapping", "ground_truth"))
    result_fields = {field.name for field in fields(__import__(
        "evaluation.four_view_inference", fromlist=["FourViewInferenceResult"]
    ).FourViewInferenceResult)}
    assert not any(token in name.lower() for name in result_fields
                   for token in ("label", "sample_id", "mapping", "ground_truth"))
