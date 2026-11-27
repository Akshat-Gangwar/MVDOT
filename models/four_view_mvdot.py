"""Four-view CICIDS-shaped wrapper around the unchanged paper reference model."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from models.paper_mvdot import PaperMvDOT
from ot.paper_sinkhorn import sinkhorn


class FourViewMvDOT(PaperMvDOT):
    """Require four independent input views and shared barycenter centers."""

    def __init__(
        self,
        input_dims: Sequence[int] = (7, 16, 14, 23),
        num_clusters: int = 20,
        latent_dim: int = 128,
        hidden_dims: Sequence[int] = (500, 500, 2000),
    ) -> None:
        if len(input_dims) != 4:
            raise ValueError(f"FourViewMvDOT requires exactly four input dimensions; got {len(input_dims)}")
        if any(int(dim) <= 0 for dim in input_dims):
            raise ValueError("All view feature dimensions must be positive")
        super().__init__(
            input_dims=list(map(int, input_dims)),
            num_clusters=num_clusters,
            latent_dim=latent_dim,
            hidden_dims=tuple(hidden_dims),
        )

    def compute_transport_plans(
        self,
        costs: Sequence[torch.Tensor],
        epsilon: float = 0.1,
        iterations: int = 80,
    ) -> list[torch.Tensor]:
        """Solve one balanced per-view plan to the shared barycenter masses."""
        if len(costs) != 4:
            raise ValueError(f"Expected four per-view cost matrices; got {len(costs)}")
        if epsilon <= 0 or iterations < 1:
            raise ValueError("epsilon and iterations must be positive")
        reference_shape = costs[0].shape
        if len(reference_shape) != 2 or reference_shape[0] < 1 or reference_shape[1] != self.num_clusters:
            raise ValueError("Each cost matrix must have shape [samples, num_clusters]")
        plans: list[torch.Tensor] = []
        for view_index, cost in enumerate(costs):
            if cost.ndim != 2 or cost.shape != reference_shape:
                raise ValueError(
                    f"Cost matrix {view_index} must have shape {tuple(reference_shape)}; got {tuple(cost.shape)}"
                )
            if cost.device != self.masses.device:
                raise ValueError("Model and transport costs must be on the same device")
            if not torch.is_floating_point(cost) or not torch.isfinite(cost).all():
                raise ValueError(f"Cost matrix {view_index} must be finite and floating point")
            source_mass = torch.full(
                (cost.shape[0],), 1.0 / cost.shape[0], dtype=cost.dtype, device=cost.device
            )
            plans.append(
                sinkhorn(
                    cost,
                    source_mass=source_mass,
                    target_mass=self.masses.to(dtype=cost.dtype),
                    epsilon=epsilon,
                    iterations=iterations,
                )
            )
        return plans


def per_view_transport_loss(
    costs: Sequence[torch.Tensor], plans: Sequence[torch.Tensor]
) -> torch.Tensor:
    """Sum transport costs after validating four per-view cost/plan pairs."""
    if len(costs) != 4 or len(plans) != 4:
        raise ValueError("Four cost matrices and four transport plans are required")
    for index, (cost, plan) in enumerate(zip(costs, plans)):
        if cost.shape != plan.shape:
            raise ValueError(f"Plan {index} shape does not match its cost matrix")
    return sum((cost * plan).sum() for cost, plan in zip(costs, plans))


__all__ = ("FourViewMvDOT", "per_view_transport_loss")
