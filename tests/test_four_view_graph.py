import pytest
import torch

from losses.four_view_graph import build_sparse_knn_graph, graph_laplacian_loss


def _dense_reference_graph(latent: torch.Tensor, neighbors: int):
    n = latent.shape[0]
    if n < 2:
        return (
            latent.new_zeros((n, n)),
            torch.zeros((n, n), dtype=torch.bool, device=latent.device),
            latent.new_tensor(1.0),
        )
    distances = torch.cdist(latent.detach(), latent.detach(), p=2).square()
    distances.fill_diagonal_(float("inf"))
    k = min(max(1, neighbors), n - 1)
    knn_distances, knn_indices = torch.topk(distances, k=k, dim=1, largest=False)
    mask = torch.zeros((n, n), dtype=torch.bool, device=latent.device)
    mask.scatter_(1, knn_indices, True)
    mask = mask | mask.T
    finite = knn_distances[torch.isfinite(knn_distances)]
    scale = finite.median().clamp_min(1e-8) if finite.numel() else distances.new_tensor(1.0)
    weights = torch.exp(-distances / scale)
    weights = torch.where(mask & torch.isfinite(distances), weights, torch.zeros_like(weights))
    weights = (weights + weights.T) * 0.5
    weights.fill_diagonal_(0.0)
    return weights, mask, scale


def _dense_reference_loss(latent: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    degree = weights.sum(dim=1)
    laplacian_product = degree[:, None] * latent - weights @ latent
    return (latent * laplacian_product).sum() / max(latent.shape[0], 1)


@pytest.mark.parametrize(
    "latent,neighbors,chunk_size",
    [
        (torch.tensor([
            [-10.0, 0.0], [-10.2, 0.1], [-9.8, -0.1], [-10.1, -0.2],
            [10.0, 0.0], [10.2, 0.1], [9.8, -0.1], [10.1, -0.2],
        ]), 1, 3),
        (torch.tensor([
            [0.0, 0.0], [0.0, 0.0], [1.0, 0.0],
            [1.0, 0.0], [2.0, 0.0], [2.0, 0.0],
        ]), 2, 2),
        (torch.randn(13, 5, generator=torch.Generator().manual_seed(17)), 3, 4),
    ],
    ids=("disconnected", "duplicate-ties", "random-chunked"),
)
def test_sparse_graph_edges_weights_loss_and_gradients_match_dense_reference(
    latent: torch.Tensor, neighbors: int, chunk_size: int,
):
    graph = build_sparse_knn_graph(latent, neighbors, chunk_size=chunk_size)
    dense_weights, dense_mask, dense_scale = _dense_reference_graph(latent, neighbors)
    expected_edges = torch.nonzero(torch.triu(dense_mask, diagonal=1), as_tuple=False)
    actual_edges = graph.edge_index.T
    assert torch.equal(actual_edges, expected_edges)
    assert torch.equal(graph.scale, dense_scale)
    if latent.shape[0] == 8 and neighbors == 1:
        assert torch.all((actual_edges[:, 0] < 4) == (actual_edges[:, 1] < 4))
    if actual_edges.numel():
        assert torch.allclose(
            graph.edge_weight,
            dense_weights[actual_edges[:, 0], actual_edges[:, 1]],
            atol=1e-6,
            rtol=1e-6,
        )

    dense_latent = latent.clone().requires_grad_(True)
    sparse_latent = latent.clone().requires_grad_(True)
    dense_loss = _dense_reference_loss(dense_latent, dense_weights)
    sparse_loss = graph_laplacian_loss(
        sparse_latent, neighbors, graph_chunk_size=chunk_size, edge_chunk_size=3
    )
    dense_gradient = torch.autograd.grad(dense_loss, dense_latent)[0]
    sparse_gradient = torch.autograd.grad(sparse_loss, sparse_latent)[0]
    assert torch.allclose(sparse_loss, dense_loss, atol=2e-6, rtol=2e-6)
    assert torch.allclose(sparse_gradient, dense_gradient, atol=2e-6, rtol=2e-6)


def test_single_sample_has_empty_edge_graph_and_zero_gradient():
    latent = torch.tensor([[2.0, -3.0]], requires_grad=True)
    graph = build_sparse_knn_graph(latent, neighbors=5, chunk_size=1)
    loss = graph_laplacian_loss(latent, neighbors=5, graph_chunk_size=1, edge_chunk_size=1)
    gradient = torch.autograd.grad(loss, latent)[0]
    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_weight.shape == (0,)
    assert loss.item() == 0.0
    assert torch.equal(gradient, torch.zeros_like(latent))
    reference_latent = latent.detach().clone().requires_grad_(True)
    dense_weights, _, _ = _dense_reference_graph(reference_latent, neighbors=5)
    dense_loss = _dense_reference_loss(reference_latent, dense_weights)
    dense_gradient = torch.autograd.grad(dense_loss, reference_latent)[0]
    assert torch.equal(loss, dense_loss)
    assert torch.equal(gradient, dense_gradient)


def test_sparse_graph_construction_rejects_invalid_chunk_size():
    with pytest.raises(ValueError, match="chunk_size"):
        build_sparse_knn_graph(torch.randn(3, 2), chunk_size=0)
