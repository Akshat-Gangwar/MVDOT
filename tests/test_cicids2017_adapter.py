from pathlib import Path
import json

import numpy as np
import pytest
import torch

from datasets.cicids2017 import (
    ALIGNMENT_RATES,
    DEFAULT_CICIDS_ROOT,
    FEATURE_DIMS,
    SAMPLE_COUNT,
    VIEW_NAMES,
    load_cicids2017_experiment,
)


@pytest.fixture(scope="module")
def cicids_root():
    if not (DEFAULT_CICIDS_ROOT / "outputs" / "mvdot_experiments").is_dir():
        pytest.skip("Local CICIDS2017 experiment data is not available")
    return DEFAULT_CICIDS_ROOT


@pytest.mark.parametrize("rate", ALIGNMENT_RATES)
def test_real_experiment_loader_returns_only_features_and_common_mask(cicids_root, rate):
    result = load_cicids2017_experiment(rate, cicids_root)
    assert isinstance(result, tuple) and len(result) == 2
    views, mask = result
    assert len(views) == 4
    assert all(isinstance(view, torch.Tensor) for view in views)
    assert [tuple(view.shape) for view in views] == [(SAMPLE_COUNT, dim) for dim in FEATURE_DIMS]
    assert all(view.dtype == torch.float32 for view in views)
    assert all(torch.isfinite(view).all() for view in views)
    assert mask.dtype == torch.bool and mask.shape == (SAMPLE_COUNT,)
    assert int(mask.sum()) == int(round(SAMPLE_COUNT * rate))
    assert not hasattr(result, "labels")
    assert not hasattr(result, "observed_order")
    assert not hasattr(result, "sample_ids")


@pytest.mark.parametrize("rate", ALIGNMENT_RATES)
def test_real_alignment_masks_are_common_and_match_rate(cicids_root, rate):
    views, mask = load_cicids2017_experiment(rate, cicids_root)
    assert len(views) == 4
    assert mask.numel() == SAMPLE_COUNT
    if rate == 1.0:
        assert torch.all(mask)
    if rate == 0.0:
        assert not torch.any(mask)


def test_real_loader_gathers_observed_order_rows(cicids_root):
    views, _ = load_cicids2017_experiment(0.5, cicids_root)
    experiment_dir = (
        Path(cicids_root) / "outputs/mvdot_experiments/n_10000_seed_20261007/align_050"
    )
    manifest = json.loads((experiment_dir / "manifest.json").read_text(encoding="utf-8"))
    outputs_root = Path(cicids_root) / "outputs"
    for name, dim, tensor in zip(VIEW_NAMES, FEATURE_DIMS, views):
        record = manifest["views"][name]
        order = np.asarray(record["observed_order"], dtype=np.int64)
        base = np.load(outputs_root / record["base_array"], mmap_mode="r", allow_pickle=False)
        expected = np.asarray(base[order[:3]])
        assert np.array_equal(tensor[:3].numpy(), expected.reshape(3, dim))


def test_loader_rejects_unsupported_rate():
    with pytest.raises(ValueError, match="alignment_rate"):
        load_cicids2017_experiment(0.4)
