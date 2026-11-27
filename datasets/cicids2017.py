"""Read-only adapter for the label-free CICIDS2017 MvDOT experiments.

Only four feature tensors and the common Boolean anchor mask are returned.
Manifest row identifiers are used for validation and gathering, then discarded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

VIEW_NAMES = (
    "view_1_flow_traffic",
    "view_2_packet",
    "view_3_tcp_connection",
    "view_4_temporal",
)
FEATURE_DIMS = (7, 16, 14, 23)
ALIGNMENT_RATES = (0.0, 0.25, 0.5, 0.75, 1.0)
SAMPLE_COUNT = 10_000
EXPERIMENT_RELATIVE_PATH = Path("outputs/mvdot_experiments/n_10000_seed_20261007")
DEFAULT_CICIDS_ROOT = Path(r"C:\Users\aksha\OneDrive\Documents\CICIDS")


def _rate_tag(rate: float) -> str:
    if not math.isfinite(rate) or rate not in ALIGNMENT_RATES:
        raise ValueError(f"alignment_rate must be one of {ALIGNMENT_RATES}; got {rate!r}")
    return f"align_{int(round(rate * 100)):03d}"


def _read_manifest(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"CICIDS experiment manifest not found: {path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be a JSON object")
    required = {
        "format_version", "alignment_rate", "sample_count", "anchor_count",
        "sample_ids", "anchor_ids", "views",
    }
    missing = required.difference(manifest)
    if missing:
        raise ValueError(f"Manifest is missing required fields: {sorted(missing)}")
    if manifest["format_version"] != 1:
        raise ValueError(f"Unsupported manifest format_version: {manifest['format_version']!r}")
    return manifest


def _integer_vector(value, name: str, length: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},); got {raw.shape}")
    # JSON [] has NumPy's default float dtype, although it contains no
    # non-integer values. Accept that representation only for a required
    # zero-length vector (the 0% anchor manifest).
    if length == 0:
        return np.empty((0,), dtype=np.int64)
    if raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer values")
    return raw.astype(np.int64, copy=False)


def _boolean_vector(value, name: str, length: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},); got {raw.shape}")
    if raw.dtype.kind != "b":
        raise ValueError(f"{name} must contain JSON Boolean values")
    return raw


def _resolve_array_path(outputs_root: Path, relative_path: str) -> Path:
    candidate = Path(relative_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"base_array must be a safe path relative to outputs/: {relative_path!r}")
    root = outputs_root.resolve()
    path = (root / candidate).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"base_array escapes outputs/: {relative_path!r}")
    return path


def load_cicids2017_experiment(
    alignment_rate: float,
    cicids_root: str | Path = DEFAULT_CICIDS_ROOT,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Load an existing 10,000-row experiment without copying full arrays.

    Returns ``(views, common_anchor_mask)``. ``views`` is a tuple of four
    contiguous float32 tensors in ``VIEW_NAMES`` order. Labels and row IDs are
    not returned or loaded from separate label files.
    """
    rate = float(alignment_rate)
    tag = _rate_tag(rate)
    project_root = Path(cicids_root)
    outputs_root = project_root / "outputs"
    experiment_dir = project_root / EXPERIMENT_RELATIVE_PATH / tag
    manifest = _read_manifest(experiment_dir / "manifest.json")

    if int(manifest["sample_count"]) != SAMPLE_COUNT:
        raise ValueError(f"Expected sample_count={SAMPLE_COUNT}, got {manifest['sample_count']!r}")
    if float(manifest["alignment_rate"]) != rate:
        raise ValueError(
            f"Manifest alignment_rate {manifest['alignment_rate']!r} does not match {rate}"
        )
    expected_anchor_count = int(math.floor(SAMPLE_COUNT * rate + 0.5))
    if int(manifest["anchor_count"]) != expected_anchor_count:
        raise ValueError(
            f"Expected {expected_anchor_count} anchors, got {manifest['anchor_count']!r}"
        )

    sample_ids = _integer_vector(manifest["sample_ids"], "sample_ids", SAMPLE_COUNT)
    if np.unique(sample_ids).size != SAMPLE_COUNT:
        raise ValueError("sample_ids must be unique")
    anchor_ids = _integer_vector(manifest["anchor_ids"], "anchor_ids", expected_anchor_count)
    if np.unique(anchor_ids).size != expected_anchor_count:
        raise ValueError("anchor_ids must be unique")
    if not np.isin(anchor_ids, sample_ids).all():
        raise ValueError("anchor_ids must be a subset of sample_ids")

    records = manifest["views"]
    if not isinstance(records, dict) or tuple(records.keys()) != VIEW_NAMES:
        raise ValueError(f"Manifest views must be exactly {VIEW_NAMES} in that order")

    gathered_views: list[torch.Tensor] = []
    common_mask: np.ndarray | None = None
    common_anchor_order: np.ndarray | None = None
    for view_name, feature_dim in zip(VIEW_NAMES, FEATURE_DIMS):
        record = records[view_name]
        if not isinstance(record, dict):
            raise ValueError(f"Manifest record for {view_name} must be an object")
        if int(record.get("feature_dim", -1)) != feature_dim:
            raise ValueError(
                f"{view_name} feature_dim must be {feature_dim}; got {record.get('feature_dim')!r}"
            )
        order = _integer_vector(
            record.get("observed_order"), f"{view_name}.observed_order", SAMPLE_COUNT
        )
        mask = _boolean_vector(
            record.get("alignment_mask"), f"{view_name}.alignment_mask", SAMPLE_COUNT
        )
        if np.unique(order).size != SAMPLE_COUNT or not np.array_equal(
            np.sort(order), np.sort(sample_ids)
        ):
            raise ValueError(f"{view_name}.observed_order must permute sample_ids")
        if int(mask.sum()) != expected_anchor_count:
            raise ValueError(
                f"{view_name} mask has {int(mask.sum())} anchors; expected {expected_anchor_count}"
            )
        if not np.array_equal(order[mask], sample_ids[mask]):
            raise ValueError(f"{view_name} does not preserve canonical order at anchor positions")
        if np.any(order[~mask] == sample_ids[~mask]):
            raise ValueError(f"{view_name} has a fixed row marked as unaligned")
        if common_mask is None:
            common_mask = mask
            common_anchor_order = order[mask]
        elif not np.array_equal(mask, common_mask) or not np.array_equal(
            order[mask], common_anchor_order
        ):
            raise ValueError("All views must share the same anchor positions and anchor order")

        array_path = _resolve_array_path(outputs_root, str(record.get("base_array", "")))
        try:
            base = np.load(array_path, mmap_mode="r", allow_pickle=False)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Feature array for {view_name} not found: {array_path}") from exc
        if base.ndim != 2 or base.shape[1] != feature_dim:
            raise ValueError(
                f"{view_name} base array must have shape [rows, {feature_dim}]; got {base.shape}"
            )
        if base.dtype != np.dtype("float32"):
            raise ValueError(f"{view_name} base array must be float32; got {base.dtype}")
        if order.min() < 0 or order.max() >= base.shape[0]:
            raise ValueError(f"{view_name}.observed_order contains out-of-range row indices")

        # Advanced indexing gathers only the selected rows from the read-only
        # memory map, never materializing the complete source matrix.
        selected = np.asarray(base[order])
        if selected.shape != (SAMPLE_COUNT, feature_dim):
            raise ValueError(
                f"{view_name} gathered shape must be {(SAMPLE_COUNT, feature_dim)}; got {selected.shape}"
            )
        if not np.isfinite(selected).all():
            raise ValueError(f"{view_name} gathered rows contain non-finite values")
        gathered_views.append(torch.from_numpy(np.ascontiguousarray(selected, dtype=np.float32)))

    if common_mask is None:
        raise ValueError("Manifest contains no view records")
    if common_anchor_order is None or not np.array_equal(
        np.sort(common_anchor_order), np.sort(anchor_ids)
    ):
        raise ValueError("anchor_ids do not agree with the common alignment mask")
    if len(gathered_views) != 4 or any(
        tensor.shape != (SAMPLE_COUNT, dim)
        for tensor, dim in zip(gathered_views, FEATURE_DIMS)
    ):
        raise ValueError("Loaded views failed the required four-view shape validation")

    permitted_mask = torch.from_numpy(np.array(common_mask, dtype=np.bool_, copy=True))
    return tuple(gathered_views), permitted_mask


__all__ = (
    "ALIGNMENT_RATES", "DEFAULT_CICIDS_ROOT", "FEATURE_DIMS", "SAMPLE_COUNT",
    "VIEW_NAMES", "load_cicids2017_experiment",
)
