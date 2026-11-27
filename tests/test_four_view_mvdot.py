import pytest
import torch

from losses.paper_objectives import reconstruction_loss
from models.four_view_mvdot import FourViewMvDOT, per_view_transport_loss


def _tiny_model():
    return FourViewMvDOT(
        input_dims=(7, 16, 14, 23), num_clusters=5, latent_dim=8,
        hidden_dims=(12, 10, 9),
    )


def test_four_view_forward_shapes_and_finite_reconstruction_transport_losses():
    torch.manual_seed(4)
    model = _tiny_model()
    views = [torch.randn(12, dim) for dim in model.input_dims]
    output = model(views)
    assert len(output["latents"]) == len(output["reconstructions"]) == 4
    assert len(output["common"]) == len(output["costs"]) == 4
    for dim, latent, reconstruction, common, cost in zip(
        model.input_dims, output["latents"], output["reconstructions"],
        output["common"], output["costs"],
    ):
        assert latent.shape == (12, 8)
        assert reconstruction.shape == (12, dim)
        assert common.shape == (12, 8)
        assert cost.shape == (12, 5)
    rec_loss = reconstruction_loss(views, output["reconstructions"])
    plans = model.compute_transport_plans(output["costs"], epsilon=0.2, iterations=200)
    transport_loss = per_view_transport_loss(output["costs"], plans)
    assert len(plans) == 4
    assert torch.isfinite(rec_loss)
    assert torch.isfinite(transport_loss)


def test_four_transport_plans_satisfy_row_and_shared_column_marginals():
    torch.manual_seed(8)
    model = _tiny_model()
    views = [torch.randn(15, dim) for dim in model.input_dims]
    output = model(views)
    plans = model.compute_transport_plans(output["costs"], epsilon=0.25, iterations=250)
    expected_rows = torch.full((15,), 1 / 15)
    for plan in plans:
        assert torch.allclose(plan.sum(dim=1), expected_rows, atol=2e-4, rtol=2e-4)
        assert torch.allclose(plan.sum(dim=0), model.masses, atol=2e-4, rtol=2e-4)


def test_four_view_model_rejects_two_view_construction_and_input():
    with pytest.raises(ValueError, match="exactly four"):
        FourViewMvDOT(input_dims=(7, 16))
    model = _tiny_model()
    with pytest.raises(ValueError, match="expected 4 views"):
        model([torch.randn(2, dim) for dim in (7, 16, 14)])


def test_transport_plan_helper_requires_four_costs():
    with pytest.raises(ValueError, match="four per-view"):
        _tiny_model().compute_transport_plans([torch.ones(3, 5)] * 2)
