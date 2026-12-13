# Core component of DyPSI (NeurIPS 2026).
"""Sensor Position Field (SPF) construction and readout.

An SPF lifts discrete sensor coordinates to a continuous field on the
reconstruction grid by superimposing anisotropic Gaussian kernels centred at
the sensor positions, peak-normalised to ``[0, 1]``. Sensor coordinates are
recovered from a generated SPF by a top-k argmax readout, optionally preceded
by a local-maximum (NMS) filter for high-density regimes where neighbouring
kernels merge into a single plateau. On unstructured meshes, ``grid_shape``
may degenerate to ``(N_vertices,)`` and the code reduces to a 1-D kernel over
the flattened vertex axis.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

__all__ = ["build_spf", "build_spf_sequence", "topk_readout"]


def _axis_coordinates(n: int) -> np.ndarray:
    """Grid coordinates along one axis, spanning ``[0, n]`` over ``n`` points."""
    return np.linspace(0.0, float(n), int(n), dtype=np.float64)


def build_spf(coords: np.ndarray, grid_shape: tuple, bandwidth: tuple) -> np.ndarray:
    """Lift discrete sensor coordinates to a continuous SPF.

    Args:
        coords: Sensor coordinates, shape ``(k, D)`` in grid units, with the
            coordinate order matching the axes of ``grid_shape``.
        grid_shape: Target grid shape, e.g. ``(H, W)`` for 2-D fields; for
            unstructured meshes this may degenerate to ``(N_vertices,)``.
        bandwidth: Per-axis Gaussian bandwidth ``sigma_d`` in grid units.

    Returns:
        SPF of shape ``grid_shape``, dtype ``float32``, peak-normalised to
        ``[0, 1]`` (a zero field is returned unchanged).
    """
    coords = np.asarray(coords, dtype=np.float64)
    grid_shape = tuple(int(n) for n in grid_shape)
    bandwidth = tuple(float(b) for b in bandwidth)

    if coords.ndim != 2 or coords.shape[1] != len(grid_shape):
        raise ValueError(
            f"coords must have shape (k, {len(grid_shape)}) for grid_shape "
            f"{grid_shape}, got {coords.shape}"
        )
    if len(bandwidth) != len(grid_shape):
        raise ValueError(
            f"bandwidth must have one sigma per grid axis ({len(grid_shape)}), "
            f"got {bandwidth}"
        )
    if any(b <= 0 for b in bandwidth):
        raise ValueError(f"bandwidth values must be positive, got {bandwidth}")

    axes = [_axis_coordinates(n) for n in grid_shape]
    grid = np.meshgrid(*axes, indexing="ij")

    field = np.zeros(grid_shape, dtype=np.float64)
    for sensor in coords:
        kernel = np.ones(grid_shape, dtype=np.float64)
        for d in range(len(grid_shape)):
            diff = grid[d] - sensor[d]
            kernel *= np.exp(-(diff ** 2) / (2.0 * bandwidth[d] ** 2))
        field += kernel

    peak = field.max()
    if peak > 0:
        field = field / peak

    return field.astype(np.float32)


def build_spf_sequence(
    trajectories: np.ndarray,
    grid_shape: tuple,
    bandwidth: tuple,
    show_progress: bool = True,
) -> np.ndarray:
    """Build SPFs for a batch of sensor trajectories.

    Args:
        trajectories: Sensor trajectories, shape ``(N, T, k, D)`` (``N``
            segments of ``T`` frames) or ``(T, k, D)`` for a single segment.
        grid_shape: Target grid shape, see :func:`build_spf`.
        bandwidth: Per-axis Gaussian bandwidth, see :func:`build_spf`.
        show_progress: Whether to display a ``tqdm`` progress bar over the
            segment axis (only used for ``(N, T, k, D)`` input).

    Returns:
        SPF array of shape ``(N, T, *grid_shape)`` or ``(T, *grid_shape)``,
        dtype ``float32``.
    """
    trajectories = np.asarray(trajectories, dtype=np.float64)
    grid_shape = tuple(int(n) for n in grid_shape)

    if trajectories.ndim == 3:
        trajectories = trajectories[None]  # (T, k, D) -> (1, T, k, D)
        squeeze = True
    elif trajectories.ndim == 4:
        squeeze = False
    else:
        raise ValueError(
            f"trajectories must have shape (N, T, k, D) or (T, k, D), "
            f"got {trajectories.shape}"
        )

    N, T = trajectories.shape[:2]
    spf = np.zeros((N, T, *grid_shape), dtype=np.float32)

    seg_range = range(N)
    if show_progress:
        from tqdm import tqdm

        seg_range = tqdm(seg_range, desc="Building SPF fields")

    for n in seg_range:
        for t in range(T):
            spf[n, t] = build_spf(trajectories[n, t], grid_shape, bandwidth)

    return spf[0] if squeeze else spf


def topk_readout(
    spf: np.ndarray,
    k: int,
    use_nms: bool = False,
    nms_size: int = 3,
) -> np.ndarray:
    """Recover ``k`` sensor coordinates from an SPF by peak extraction.

    With ``use_nms=False`` this is a plain top-k argmax over the flattened
    field. With ``use_nms=True`` a local-maximum filter of footprint
    ``nms_size`` is applied first and only strict local maxima are considered
    (useful at high sensor densities, where overlapping kernels would
    otherwise place several reads on one merged plateau). If fewer than ``k``
    local maxima exist, the remaining reads fall back to the strongest
    non-selected argmax locations.

    Args:
        spf: Sensor Position Field of arbitrary dimension ``D``.
        k: Number of sensor coordinates to extract.
        use_nms: Whether to restrict candidates to local maxima before the
            top-k selection.
        nms_size: Footprint of the local-maximum filter (per axis), used only
            when ``use_nms=True``.

    Returns:
        Coordinates of shape ``(k, D)``, dtype ``float32``, in grid units with
        the axis order of ``spf``.
    """
    spf = np.asarray(spf, dtype=np.float32)
    if spf.ndim < 1:
        raise ValueError(f"spf must be at least 1-D, got shape {spf.shape}")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    k = min(k, spf.size)

    if use_nms:
        from scipy.ndimage import maximum_filter

        local_max = maximum_filter(spf, size=nms_size, mode="nearest") == spf
        candidate_idx = np.flatnonzero(local_max.ravel())
        # Order candidates by descending field value.
        candidate_idx = candidate_idx[
            np.argsort(spf.ravel()[candidate_idx], kind="stable")[::-1]
        ]
        if candidate_idx.size < k:
            # Top up with the strongest remaining argmax locations
            # (deterministic, no duplicates).
            order = np.argsort(spf.ravel(), kind="stable")[::-1]
            chosen = set(candidate_idx.tolist())
            extra = [i for i in order.tolist() if i not in chosen]
            candidate_idx = np.concatenate(
                [candidate_idx, np.asarray(extra[: k - candidate_idx.size])]
            )
        top_flat = candidate_idx[:k]
    else:
        order = np.argsort(spf.ravel(), kind="stable")[::-1]
        top_flat = order[:k]

    coords = np.stack(np.unravel_index(top_flat, spf.shape), axis=-1)
    return coords.astype(np.float32)
