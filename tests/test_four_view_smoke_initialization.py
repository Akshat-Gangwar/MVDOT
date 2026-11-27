import torch

from losses.paper_objectives import reconstruction_loss
from models.four_view_mvdot import FourViewMvDOT
from scripts.run_cicids_four_view_smoke import _initialize_barycenter


def _model():
    return FourViewMvDOT((7, 16, 14, 23), num_clusters=4, latent_dim=6, hidden_dims=(10, 8))


def test_center_initialization_forward_does_not_retain_autograd_graph():
    torch.manual_seed(31)
    model = _model()
    views = [torch.randn(9, dim) for dim in model.input_dims]
    observations = []

    def inspect_forward(_module, _inputs, output):
        observations.append((torch.is_grad_enabled(), tuple(
            (tensor.requires_grad, tensor.grad_fn)
            for tensor in output["latents"] + output["costs"]
        )))

    hook = model.register_forward_hook(inspect_forward)
    try:
        result = _initialize_barycenter(model, views, seed=31, iterations=2)
    finally:
        hook.remove()
    assert result is None
    assert len(observations) == 1
    grad_enabled, graph_state = observations[0]
    assert not grad_enabled
    assert all(not requires_grad and grad_fn is None for requires_grad, grad_fn in graph_state)
    assert model.centers.grad is None


def test_normal_training_forward_still_produces_nonzero_gradients_after_initialization():
    torch.manual_seed(32)
    model = _model()
    views = [torch.randn(9, dim) for dim in model.input_dims]
    _initialize_barycenter(model, views, seed=32, iterations=2)
    outputs = model(views)
    reconstruction = reconstruction_loss(views, outputs["reconstructions"])
    transport_proxy = sum(cost.mean() for cost in outputs["costs"])
    (reconstruction + transport_proxy).backward()
    encoder_gradient = model.autoencoders[0].encoder[0].weight.grad
    mapping_gradient = model.mapping.weight.grad
    assert encoder_gradient is not None and torch.isfinite(encoder_gradient).all()
    assert mapping_gradient is not None and torch.isfinite(mapping_gradient).all()
    assert encoder_gradient.norm().item() > 0
    assert mapping_gradient.norm().item() > 0
