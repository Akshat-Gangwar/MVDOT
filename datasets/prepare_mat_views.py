"""Convert a standard multi-view .mat benchmark to the .pt layout.

Three .mat layouts are read: ``X`` (1 x V cell) with ``gt`` labels, as in
CPM-Nets' CUB; ``X1`` ... ``XV`` with ``Y`` labels, as in MFLVC's Caltech-5V
and NoisyMNIST-30000; and the train/tune/test split of Wang et al.'s
NoisyMNIST (``X1``/``XV1``/``XTe1``, ``X2``/``XV2``/``XTe2`` with
``trainLabel``/``tuneLabel``/``testLabel``), whose splits are concatenated
into one 70,000-sample set. Views may be stored samples x features or
features x samples. Rows are shuffled once with a fixed seed because
PaperAlignedRateDataset treats the first rows as the aligned set and these
files are sorted by class. By default each feature is min-max scaled to
[0, 1]; the paper does not state its preprocessing, so this is a choice
(MFLVC's loader uses the same scaling for Caltech-5V). ``--scale none`` keeps
the stored values, e.g. NoisyMNIST pixels that are already in [0, 1].
"""
import argparse
import re
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch


SPLITS = (("", "trainLabel"), ("V", "tuneLabel"), ("Te", "testLabel"))


def load_split_views(data):
    """Concatenate the train/tune/test splits of each view (Wang et al.'s NoisyMNIST)."""
    labels = np.concatenate([np.asarray(data[label]).reshape(-1) for _, label in SPLITS]).astype(np.int64)
    view_ids = sorted(int(key[1:]) for key in data if re.fullmatch(r"X\d+", key))
    views = [
        np.concatenate([np.asarray(data[f"X{split}{v}"], dtype=np.float64) for split, _ in SPLITS])
        for v in view_ids
    ]
    for view in views:
        if view.shape[0] != labels.shape[0]:
            raise ValueError(f"view shape {view.shape} does not match {labels.shape[0]} labels")
    return views, labels - labels.min()


def load_views(path):
    data = sio.loadmat(path)
    if all(key in data for key in ("X1", "XV1", "XTe1", "trainLabel", "tuneLabel", "testLabel")):
        return load_split_views(data)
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
    parser.add_argument("--scale", choices=("minmax", "none"), default="minmax",
                        help="minmax: per-feature [0, 1] scaling; none: keep stored values")
    args = parser.parse_args()

    views, labels = load_views(args.mat)
    keep = args.views if args.views is not None else list(range(len(views)))
    if len(keep) < 2:
        raise ValueError("keep at least two views")
    order = np.random.default_rng(args.seed).permutation(labels.shape[0])
    scale = min_max if args.scale == "minmax" else (lambda view: view)
    selected = [torch.as_tensor(scale(views[index])[order], dtype=torch.float32) for index in keep]
    payload = {
        "views": selected,
        "labels": torch.as_tensor(labels[order]),
        "source": str(args.mat.name),
        "source_views": keep,
        "shuffle_seed": args.seed,
        "scale": args.scale,
    }
    if len(selected) == 2:
        payload["view1"], payload["view2"] = selected
    torch.save(payload, args.output)
    print(f"Saved {args.output}: samples={labels.shape[0]} dims={[v.shape[1] for v in selected]} "
          f"clusters={np.unique(labels).size}")


if __name__ == "__main__":
    main()
