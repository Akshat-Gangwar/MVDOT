"""Convert a standard multi-view .mat benchmark to the .pt layout.

Two .mat layouts are read: ``X`` (1 x V cell) with ``gt`` labels, as in
CPM-Nets' CUB, and ``X1`` ... ``XV`` with ``Y`` labels, as in MFLVC's
Caltech-5V. Views may be stored samples x features or features x samples. Rows
are shuffled once with a fixed seed because PaperAlignedRateDataset treats the
first rows as the aligned set and these files are sorted by class. Each feature
is min-max scaled to [0, 1]; the paper does not state its preprocessing, so this
is a choice (MFLVC's loader uses the same scaling for Caltech-5V).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch


def load_views(path):
    data = sio.loadmat(path)
    label_key = next(key for key in ("gt", "Y", "y", "labels") if key in data)
    labels = np.asarray(data[label_key]).reshape(-1).astype(np.int64)
    if "X" in data:
        cells = list(data["X"].reshape(-1))
    else:
        keys = sorted((key for key in data if re.fullmatch(r"X\d+", key)), key=lambda key: int(key[1:]))
        if not keys:
            raise KeyError("expected an X cell array or X1..XV variables")
        cells = [data[key] for key in keys]
    views = []
    for cell in cells:
        view = np.asarray(cell, dtype=np.float64)
        if view.shape[0] != labels.shape[0]:
            view = view.T
        if view.shape[0] != labels.shape[0]:
            raise ValueError(f"view shape {view.shape} does not match {labels.shape[0]} labels")
        views.append(view)
    return views, labels - labels.min()


def min_max(view):
    low = view.min(axis=0, keepdims=True)
    span = view.max(axis=0, keepdims=True) - low
    return (view - low) / np.where(span > 0, span, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, nargs="+", default=None,
                        help="view indices to keep, in order (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    views, labels = load_views(args.mat)
    keep = args.views if args.views is not None else list(range(len(views)))
    if len(keep) < 2:
        raise ValueError("keep at least two views")
    order = np.random.default_rng(args.seed).permutation(labels.shape[0])
    selected = [torch.as_tensor(min_max(views[index])[order], dtype=torch.float32) for index in keep]
    payload = {
        "views": selected,
        "labels": torch.as_tensor(labels[order]),
        "source": str(args.mat.name),
        "source_views": keep,
        "shuffle_seed": args.seed,
    }
    if len(selected) == 2:
        payload["view1"], payload["view2"] = selected
    torch.save(payload, args.output)
    print(f"Saved {args.output}: samples={labels.shape[0]} dims={[v.shape[1] for v in selected]} "
          f"clusters={np.unique(labels).size}")


if __name__ == "__main__":
    main()
