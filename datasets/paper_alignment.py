from pathlib import Path

import torch
from torch.utils.data import Dataset


class PaperAlignedRateDataset(Dataset):
    """Multi-view dataset with the first ``round(N * aligned_rate)`` rows aligned.

    View 0 keeps its row order. Every other view gets its own derangement of the
    unaligned rows, so no unaligned row of any view is paired with its true
    counterpart in any other view. Items are ``(views, labels, aligned, index)``
    where ``views`` and ``labels`` are per-view lists.
    """

    def __init__(self, path="datasets/noisymnist.pt", aligned_rate=0.0, seed=42):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        if not 0.0 <= aligned_rate <= 1.0:
            raise ValueError("aligned_rate must be between 0 and 1")

        try:
            data = torch.load(self.path, map_location="cpu", weights_only=True)
        except TypeError:
            data = torch.load(self.path, map_location="cpu")

        if isinstance(data, dict) and "views" in data:
            views = list(data["views"])
            labels = self._get_tensor(data, ("labels", "label", "y", "targets"))
        elif isinstance(data, dict):
            views = [
                self._get_tensor(data, ("view1", "view_1", "x1", "view1_data")),
                self._get_tensor(data, ("view2", "view_2", "x2", "view2_data")),
            ]
            labels = self._get_tensor(data, ("labels", "label", "y", "targets"))
        elif isinstance(data, (tuple, list)) and len(data) >= 3:
            views, labels = list(data[:2]), data[2]
        else:
            raise ValueError("Expected a dictionary with views (or view1/view2) and labels")
        if len(views) < 2:
            raise ValueError("At least two views are required")

        self.views = [self._flatten(view).float().contiguous() for view in views]
        self.labels = labels.long().reshape(-1).contiguous()
        for view in self.views:
            if view.shape[0] != self.labels.shape[0]:
                raise ValueError("Every view must have one row per label")
            if not torch.isfinite(view).all():
                raise ValueError("Dataset contains non-finite values")
        if any(view.max() > 1.0 for view in self.views):
            self.views = [view / 255.0 for view in self.views]

        self.num_views = len(self.views)
        self.aligned_count = int(round(len(self.labels) * aligned_rate))
        self.aligned_rate = aligned_rate
        generator = torch.Generator().manual_seed(seed)
        remaining = torch.arange(self.aligned_count, len(self.labels), dtype=torch.long)
        # view_indices[v][i] is the sample stored in row i of view v.
        self.view_indices = [torch.arange(len(self.labels), dtype=torch.long)]
        for _ in range(1, self.num_views):
            indices = torch.arange(len(self.labels), dtype=torch.long)
            if remaining.numel() > 1:
                permutation = torch.randperm(remaining.numel(), generator=generator)
                while torch.any(permutation == torch.arange(remaining.numel())):
                    permutation = torch.randperm(remaining.numel(), generator=generator)
                indices[remaining] = remaining[permutation]
            self.view_indices.append(indices)

    # Two-view names kept for existing callers.
    @property
    def view1(self):
        return self.views[0]

    @property
    def view2(self):
        return self.views[1]

    @property
    def view2_indices(self):
        return self.view_indices[1]

    @staticmethod
    def _get_tensor(data, candidates):
        for key in candidates:
            if key in data:
                value = data[key]
                if torch.is_tensor(value):
                    return value
        raise KeyError(f"Could not find a tensor for any key in {candidates}")

    @staticmethod
    def _flatten(value):
        tensor = torch.as_tensor(value)
        if tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)
        if tensor.ndim != 2:
            raise ValueError("Each view must have shape [samples, features]")
        return tensor

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, index):
        rows = [int(indices[index]) for indices in self.view_indices]
        return (
            [view[row] for view, row in zip(self.views, rows)],
            [self.labels[row] for row in rows],
            index < self.aligned_count,
            index,
        )
