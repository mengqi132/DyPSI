# Core component of DyPSI (NeurIPS 2026).
"""Joint latent dataset for the DyPSI joint diffusion model.

Aligns physical-field FTM cores (shape ``(T_total, R1_phy, R2, R3)``) with
per-segment SPF cores (shape ``(N_seg, seg_len, R1_sen, R2, R3)``) by the
sliding window -- segment ``i`` pairs with physical frames ``[i * stride,
i * stride + seg_len)`` -- and concatenates the cores along the channel mode
``R1``, yielding segments of shape ``(seg_len, R1_phy + R1_sen, R2, R3)``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["build_joint_cores", "JointCoreDataset"]


def build_joint_cores(
    phy_cores: np.ndarray,
    sen_cores: np.ndarray,
    seg_len: int,
    stride: int,
) -> np.ndarray:
    """Align physical and SPF FTM cores and concatenate along the channel mode.

    Cores may carry 2 or 3 spatial rank modes (the latter for 3D-spatial
    benchmarks such as car aerodynamics).

    Args:
        phy_cores: Physical-field FTM cores, shape ``(T_total, R1_phy,
            *spatial)``; a leading singleton batch axis ``(1, T_total, ...)``
            is squeezed.
        sen_cores: SPF FTM cores, shape ``(N_seg, seg_len, R1_sen, *spatial)``.
        seg_len: Sliding-window length (frames per segment).
        stride: Sliding-window stride; segment ``i`` covers physical frames
            ``[i * stride, i * stride + seg_len)``.

    Returns:
        Joint cores of shape ``(N_seg, seg_len, R1_phy + R1_sen, *spatial)``,
        dtype ``float32``. Channel order: physical channels first, then SPF.

    Raises:
        ValueError: On shape mismatches (per-segment length, spatial rank
            count or sizes, or insufficient physical frames for the requested
            windows).
    """
    phy_cores = np.asarray(phy_cores, dtype=np.float32)
    sen_cores = np.asarray(sen_cores, dtype=np.float32)

    if phy_cores.ndim >= 4 and phy_cores.shape[0] == 1:
        phy_cores = phy_cores.squeeze(0)
    if phy_cores.ndim not in (4, 5):
        raise ValueError(
            f"phy_cores must have shape (T_total, R1_phy, *spatial) with 2 or 3 "
            f"spatial modes (optionally with a leading singleton batch axis), "
            f"got {phy_cores.shape}"
        )
    n_spatial = phy_cores.ndim - 2
    if sen_cores.ndim != n_spatial + 3:
        raise ValueError(
            f"sen_cores must have shape (N_seg, seg_len, R1_sen, *spatial) with "
            f"{n_spatial} spatial modes, got {sen_cores.shape}"
        )

    T_total, R1_phy = phy_cores.shape[0], phy_cores.shape[1]
    spatial_phy = phy_cores.shape[2:]
    N_seg, T_sen, R1_sen = sen_cores.shape[0], sen_cores.shape[1], sen_cores.shape[2]
    spatial_sen = sen_cores.shape[3:]

    if T_sen != seg_len:
        raise ValueError(
            f"sen_cores segment length {T_sen} does not match seg_len={seg_len}"
        )
    if spatial_sen != spatial_phy:
        raise ValueError(
            f"spatial ranks mismatch: phy {spatial_phy} vs sen {spatial_sen}"
        )
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")

    max_end = (N_seg - 1) * stride + seg_len
    if max_end > T_total:
        raise ValueError(
            f"physical cores too short: {N_seg} segments with seg_len={seg_len} "
            f"and stride={stride} require {max_end} frames, got {T_total}"
        )

    joint = np.empty((N_seg, seg_len, R1_phy + R1_sen, *spatial_phy), dtype=np.float32)
    for i in range(N_seg):
        start = i * stride
        joint[i] = np.concatenate(
            [phy_cores[start : start + seg_len], sen_cores[i]], axis=1
        )
    return joint


class JointCoreDataset(Dataset):
    """Dataset of joint field+SPF latent cores for joint diffusion training.

    Attributes:
        data: Joint cores as a CPU ``float32`` tensor of shape
            ``(N, seg_len, C, *spatial)`` with ``C = R1_phy + R1_sen``
            (channel-normalised if ``normalize=True``).
        t_grid: Per-segment time grid of shape ``(N, seg_len, 1)``, linearly
            spaced in ``[0, 1]``.
        mean: Per-channel mean, broadcastable to the joint-core shape.
        std: Per-channel standard deviation, same shape.

    Args:
        phy_core_path: Path to a ``.npy`` file with physical-field FTM cores,
            shape ``(T_total, R1_phy, *spatial)``.
        sen_core_path: Path to a ``.npy`` file with SPF FTM cores, shape
            ``(N_seg, seg_len, R1_sen, *spatial)``.
        seg_len: Sliding-window length (frames per segment).
        stride: Sliding-window stride.
        normalize: Whether to normalise each channel to zero mean / unit
            variance using statistics over all segments and frames.
    """

    def __init__(
        self,
        phy_core_path: str,
        sen_core_path: str,
        seg_len: int = 16,
        stride: int = 5,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.seg_len = seg_len
        self.stride = stride

        phy_cores = np.load(phy_core_path)
        sen_cores = np.load(sen_core_path)
        joint = build_joint_cores(phy_cores, sen_cores, seg_len, stride)

        self.n_segments = joint.shape[0]
        n_channels = joint.shape[2]

        # Per-channel statistics over segments, frames and spatial rank modes.
        reduce_axes = tuple(ax for ax in range(joint.ndim) if ax != 2)
        stat_shape = (1, 1, n_channels) + (1,) * (joint.ndim - 3)
        if normalize:
            self.mean = joint.mean(axis=reduce_axes).reshape(stat_shape)
            self.std = joint.std(axis=reduce_axes).reshape(stat_shape) + 1e-8
            joint = (joint - self.mean) / self.std
        else:
            self.mean = np.zeros(stat_shape, dtype=np.float32)
            self.std = np.ones(stat_shape, dtype=np.float32)

        self.mean = self.mean.astype(np.float32)
        self.std = self.std.astype(np.float32)

        self.data = torch.from_numpy(joint.astype(np.float32))  # CPU tensor
        self.t_grid = (
            torch.linspace(0, 1, seg_len).view(1, -1, 1).repeat(self.n_segments, 1, 1)
        )

    def __len__(self) -> int:
        return self.n_segments

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(data[idx], t_grid[idx])`` with shapes ``(seg_len, C,
        *spatial)`` and ``(seg_len, 1)``."""
        return self.data[idx], self.t_grid[idx]

    def get_norm_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(mean, std)``, each broadcastable to the joint-core shape
        (per-channel statistics), for denormalisation of generated cores."""
        return self.mean, self.std

    def save_joint_cores(self, path: str) -> None:
        """Save the (normalised) joint cores and per-channel statistics to
        ``path`` via ``np.savez`` (keys ``joint_cores``, ``mean``, ``std``)."""
        np.savez(
            path,
            joint_cores=self.data.numpy(),
            mean=self.mean,
            std=self.std,
        )
