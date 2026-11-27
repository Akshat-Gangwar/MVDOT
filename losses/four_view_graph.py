"""Memory-bounded exact-definition kNN graph regularization for four-view runs."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparseKNNGraph:
    """Undirected graph edges ``(i, j)`` with ``i < j`` and detached weights."""

    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    scale: torch.Tensor


@torch.no_grad()
def build_sparse_knn_graph(
    latent: torch.Tensor,
    neighbors: int = 10,
    chunk_size: int = 512,
) -> SparseKNNGraph:
    """Build the same symmetrized kNN graph as ``_knn_laplacian`` without NxN storage.

    Each row's exact top-k selection is performed over all N columns. Only a
    ``chunk_size x N`` distance block and the N*k selected directed edges are
    retained. The scale is the median over all finite directed kNN distances,
    matching the dense implementation's convention. Since pairwise Euclidean
    distances are symmetric, averaging selected directional weights for an
    undirected edge reproduces ``(W + W.T) / 2``; an edge selected in only one
    direction has the same weight in the reverse direction before averaging.
    Diagonal entries are excluded exactly as in the dense construction.
    """
    if latent.ndim != 2:
        raise ValueError("latent must be a two-dimensional [samples, dimensions] tensor")
    if not torch.is_floating_point(latent):
        raise ValueError("latent must be floating point")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    n = latent.shape[0]
    if n < 2:
        empty_index = torch.empty((2, 0), dtype=torch.long, device=latent.device)
        empty_weight = latent.new_empty((0,))
        return SparseKNNGraph(empty_index, empty_weight, latent.new_tensor(1.0))

    k = min(max(1, int(neighbors)), n - 1)
    detached = latent.detach()
    row_parts: list[torch.Tensor] = []
    col_parts: list[torch.Tensor] = []
    distance_parts: list[torch.Tensor] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        distances = torch.cdist(detached[start:end], detached, p=2)
        distances.square_()
        local_rows = torch.arange(end - start, device=latent.device)
        global_rows = torch.arange(start, end, device=latent.device)
        distances[local_rows, global_rows] = torch.inf
        selected_distances, selected_columns = torch.topk(
            distances, k=k, dim=1, largest=False
        )
        row_parts.append(global_rows[:, None].expand_as(selected_columns).reshape(-1))
        col_parts.append(selected_columns.reshape(-1))
        distance_parts.append(selected_distances.reshape(-1))

    directed_rows = torch.cat(row_parts)
    directed_cols = torch.cat(col_parts)
    directed_distances = torch.cat(distance_parts)
    finite = torch.isfinite(directed_distances)
    finite_distances = directed_distances[finite]
    if finite_distances.numel():
        scale = finite_distances.median().clamp_min(1e-8)
    else:
        # For finite latent inputs and N>=2, top-k always has finite neighbors.
        # Match the dense path's fallback scale for degenerate non-finite input.
        scale = latent.new_tensor(1.0)

    lower = torch.minimum(directed_rows, directed_cols)
    upper = torch.maximum(directed_rows, directed_cols)
    edge_keys = lower * n + upper
    unique_keys, inverse = torch.unique(edge_keys, sorted=True, return_inverse=True)
    directed_weights = torch.where(
        finite,
        torch.exp(-directed_distances / scale),
        torch.zeros_like(directed_distances),
    )
    weight_sums = torch.zeros(unique_keys.numel(), dtype=latent.dtype, device=latent.device)
    weight_counts = torch.zeros_like(weight_sums)
    weight_sums.scatter_add_(0, inverse, directed_weights)
    weight_counts.scatter_add_(0, inverse, torch.ones_like(directed_weights))
    edge_weights = weight_sums / weight_counts.clamp_min(1.0)
    edge_rows = torch.div(unique_keys, n, rounding_mode="floor")
    edge_cols = unique_keys.remainder(n)
    return SparseKNNGraph(torch.stack((edge_rows, edge_cols)), edge_weights, scale)


def graph_laplacian_loss(
    latent: torch.Tensor,
    neighbors: int = 10,
    *,
    graph_chunk_size: int = 512,
    edge_chunk_size: int = 16_384,
) -> torch.Tensor:
    """Evaluate the dense Laplacian quadratic form from sparse undirected edges.

    For symmetric W with zero diagonal,
    ``z.T @ (D-W) @ z = sum_{i<j} W_ij ||z_i-z_j||^2``. Dividing by N
    preserves the original reduction convention. Graph topology and edge
    weights are detached; latent differences remain differentiable.
    """
    if edge_chunk_size < 1:
        raise ValueError("edge_chunk_size must be positive")
    graph = build_sparse_knn_graph(latent, neighbors, chunk_size=graph_chunk_size)
    n = latent.shape[0]
    if graph.edge_weight.numel() == 0:
        return latent.sum() * 0.0

    edge_rows, edge_cols = graph.edge_index
    total = latent.new_zeros(())
    for start in range(0, edge_rows.numel(), edge_chunk_size):
        end = min(start + edge_chunk_size, edge_rows.numel())
        difference = latent.index_select(0, edge_rows[start:end]) - latent.index_select(
            0, edge_cols[start:end]
        )
        squared_distance = difference.square().sum(dim=1)
        total = total + (
            graph.edge_weight[start:end] * squared_distance
        ).sum()
    return total / max(n, 1)


__all__ = ("SparseKNNGraph", "build_sparse_knn_graph", "graph_laplacian_loss")
