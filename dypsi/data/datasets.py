# Core component of DyPSI (NeurIPS 2026).
"""Loaders and preprocessing helpers for the three DyPSI benchmarks.

Raw data are not redistributed with this repository -- obtain them from the
original sources (see each function's docstring and README.md).
"""

from __future__ import annotations

import pickle
from typing import Dict, Optional, Tuple, Union

import numpy as np

__all__ = [
    "load_turbulent_flow",
    "load_sea_temperature",
    "load_car_aerodynamics",
    "train_test_split_sequence",
]


def load_turbulent_flow(
    path: str, num_frames: "int | None" = None
) -> np.ndarray:
    """Load the turbulent channel-flow benchmark.

    Source: Senseiver dataset (Santos et al., 2023,
    https://github.com/google/senseiver -- turbulent-flow component). The raw
    release is a pickle file with a single array of shape
    ``(10000, 128, 48, 1)``.

    Args:
        path: Path to the raw pickle file.
        num_frames: If given, keep only the first ``num_frames`` snapshots.

    Returns:
        Array of shape ``(T, 128, 48)`` if the trailing singleton channel axis
        is present (it is squeezed), otherwise ``(T, 128, 48, C)``; dtype
        ``float32``.
    """
    with open(path, "rb") as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        for key in ("fields", "data", "u", "velocity"):
            if key in data:
                data = data[key]
                break
        else:
            raise KeyError(
                f"Could not find a field array in {path}; available keys: "
                f"{sorted(data.keys())}"
            )

    fields = np.asarray(data, dtype=np.float32)
    if fields.ndim < 3:
        raise ValueError(
            f"Expected a (T, H, W[, C]) field array, got shape {fields.shape}"
        )
    # Squeeze a trailing singleton channel axis: (T, 128, 48, 1) -> (T, 128, 48).
    while fields.ndim > 3 and fields.shape[-1] == 1:
        fields = fields[..., 0]

    if num_frames is not None:
        fields = fields[:num_frames]
    return fields


def _downsample_to(
    fields: np.ndarray, target_hw: Tuple[int, int]
) -> np.ndarray:
    """Downsample ``(T, H, W)`` fields to ``target_hw``.

    Uses a NaN-aware block mean for integer downsampling ratios, otherwise
    strided sampling. Land pixels (NaN) stay NaN.
    """
    T, H, W = fields.shape
    th, tw = target_hw
    if (H, W) == (th, tw):
        return fields
    if H % th == 0 and W % tw == 0:
        fh, fw = H // th, W // tw
        blocked = fields.reshape(T, th, fh, tw, fw)
        with np.errstate(invalid="ignore"):
            sums = np.nansum(blocked, axis=(2, 4))
            counts = np.sum(~np.isnan(blocked), axis=(2, 4))
        out = np.full((T, th, tw), np.nan, dtype=np.float32)
        np.divide(sums, counts, out=out, where=counts > 0)
        return out
    # Non-integer ratio: nearest strided sampling.
    ys = np.linspace(0, H - 1, th).round().astype(int)
    xs = np.linspace(0, W - 1, tw).round().astype(int)
    return fields[:, ys][:, :, xs]


def load_sea_temperature(
    path: str,
    start_date=None,
    end_date=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the GLORYS12 sea-surface temperature (SST) benchmark.

    Source: GLORYS12 reanalysis (Lellouche et al., 2021, Copernicus Marine
    Service, https://doi.org/10.48670/moi-00021). The raw daily fields are
    downsampled to 1 degree resolution, i.e. ``(T, 360, 180)`` in
    ``(lon, lat)``-aligned grid order; ocean-only values, land pixels are NaN.

    Supported containers (dispatched by file extension):

    - ``.npz``: SST array under one of the keys ``sst``, ``thetao``,
      ``fields`` or ``data`` (shape ``(T, H, W)`` or ``(T, depth, H, W)``; the
      surface level is taken). An optional boolean key ``land_mask`` /
      ``mask`` of shape ``(H, W)`` is used if present.
    - ``.nc`` / ``.nc4``: read with ``netCDF4`` (optional dependency);
      variable ``thetao`` or ``sst``.
    - ``.h5`` / ``.hdf5``: read with ``h5py`` (optional dependency); dataset
      ``sst`` or ``thetao``.

    Args:
        path: Path to the SST file.
        start_date: Optional inclusive lower date bound. Applied only when the
            file provides a per-frame ``time`` coordinate that can be parsed
            as ``numpy.datetime64``; otherwise ignored with a warning.
        end_date: Optional inclusive upper date bound (same handling).

    Returns:
        ``(fields, land_mask)`` where ``fields`` has shape ``(T, 360, 180)``,
        dtype ``float32`` with NaN on land, and ``land_mask`` is a boolean
        array of shape ``(360, 180)`` (True on land).
    """
    lower = path.lower()

    time = None
    land_mask = None

    if lower.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            arr_key = next(
                (k for k in ("sst", "thetao", "fields", "data") if k in keys), None
            )
            if arr_key is None:
                raise KeyError(
                    f"No SST array found in {path}; available keys: {sorted(keys)}"
                )
            fields = np.asarray(z[arr_key], dtype=np.float32)
            for mask_key in ("land_mask", "mask"):
                if mask_key in keys:
                    land_mask = np.asarray(z[mask_key]).astype(bool)
                    break
            if "time" in keys:
                time = np.asarray(z["time"])
    elif lower.endswith((".nc", ".nc4")):
        try:
            import netCDF4
        except ImportError as e:
            raise ImportError(
                "Reading NetCDF SST files requires the optional dependency "
                "'netCDF4' (pip install netCDF4)."
            ) from e
        with netCDF4.Dataset(path) as ds:
            var_name = next(
                (k for k in ("thetao", "sst") if k in ds.variables), None
            )
            if var_name is None:
                raise KeyError(
                    f"No SST variable found in {path}; variables: "
                    f"{list(ds.variables)}"
                )
            fields = np.asarray(ds.variables[var_name][:], dtype=np.float32)
            if "time" in ds.variables:
                time = np.asarray(ds.variables["time"][:])
    elif lower.endswith((".h5", ".hdf5")):
        try:
            import h5py
        except ImportError as e:
            raise ImportError(
                "Reading HDF5 SST files requires the optional dependency "
                "'h5py' (pip install h5py)."
            ) from e
        with h5py.File(path, "r") as f:
            key = next((k for k in ("sst", "thetao", "fields") if k in f), None)
            if key is None:
                raise KeyError(
                    f"No SST dataset found in {path}; keys: {list(f.keys())}"
                )
            fields = np.asarray(f[key][:], dtype=np.float32)
            if "time" in f:
                time = np.asarray(f["time"][:])
    else:
        raise ValueError(
            f"Unsupported SST container for {path!r}; expected .npz, .nc/.nc4 "
            "or .h5/.hdf5"
        )

    # (T, depth, H, W) -> surface level; (T, H, W, 1) -> squeeze channel.
    if fields.ndim == 4:
        if fields.shape[-1] == 1:
            fields = fields[..., 0]
        else:
            fields = fields[:, 0]  # surface depth level
    if fields.ndim != 3:
        raise ValueError(
            f"Expected SST fields of shape (T, H, W), got {fields.shape}"
        )

    # Optional temporal subsetting.
    if (start_date is not None or end_date is not None):
        if time is not None:
            time = np.asarray(time).astype("datetime64[D]")
            keep = np.ones(len(time), dtype=bool)
            if start_date is not None:
                keep &= time >= np.datetime64(start_date)
            if end_date is not None:
                keep &= time <= np.datetime64(end_date)
            fields = fields[keep]
        else:
            print(
                "Warning: no parseable time coordinate found; "
                "start_date/end_date ignored."
            )

    fields = _downsample_to(fields, (360, 180)).astype(np.float32)

    if land_mask is None:
        # Land = pixels that are NaN in every frame.
        land_mask = np.all(np.isnan(fields), axis=0)
    else:
        if land_mask.shape != (360, 180):
            land_mask = _downsample_to(
                land_mask.astype(np.float32)[None], (360, 180)
            )[0] > 0.5
        land_mask = land_mask.astype(bool)

    return fields, land_mask


def load_car_aerodynamics(path: str) -> Tuple[np.ndarray, dict]:
    """Load the OpenFOAM car-aerodynamics surface-pressure benchmark.

    Source: car surface meshes from ShapeNet (Chang et al., 2015,
    https://shapenet.org) with surface pressure fields simulated in OpenFOAM.
    Each sample is the scalar pressure on the 95,428 vertices of the
    (unstructured, 3-D) car surface mesh.

    Supported containers:

    - ``.npz``: pressure array under one of the keys ``pressure``, ``fields``,
      ``data`` (shape ``(N_samples, 95428)``); mesh arrays ``vertices``
      (``(V, 3)``), ``faces`` (``(F, 3)``) and optionally ``geodesic`` /
      ``geodesic_distances`` (``(V, V)`` pairwise geodesic distances).
    - ``.pkl`` / ``.pickle``: a dict with the same keys.

    Args:
        path: Path to the ``.npz`` or pickle file.

    Returns:
        ``(fields, mesh_info)`` where ``fields`` has shape
        ``(N_samples, 95428)`` (dtype ``float32``) and ``mesh_info`` is a dict
        containing ``vertices`` and ``faces`` when present in the file, plus
        ``geodesic`` pairwise distances when available.
    """
    lower = path.lower()

    if lower.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            store = {k: z[k] for k in z.files}
    elif lower.endswith((".pkl", ".pickle")):
        with open(path, "rb") as f:
            store = pickle.load(f)
        if not isinstance(store, dict):
            raise ValueError(
                f"Expected a dict in {path}, got {type(store).__name__}"
            )
    else:
        raise ValueError(
            f"Unsupported container for {path!r}; expected .npz or .pkl/.pickle"
        )

    arr_key = next(
        (k for k in ("pressure", "fields", "data") if k in store), None
    )
    if arr_key is None:
        raise KeyError(
            f"No pressure array found in {path}; available keys: {sorted(store)}"
        )
    fields = np.asarray(store[arr_key], dtype=np.float32)
    if fields.ndim == 1:
        fields = fields[None]
    if fields.ndim != 2:
        raise ValueError(
            f"Expected pressure fields of shape (N_samples, n_vertices), "
            f"got {fields.shape}"
        )

    mesh_info: Dict[str, np.ndarray] = {}
    for key in ("vertices", "faces", "geodesic", "geodesic_distances"):
        if key in store:
            out_key = "geodesic" if key == "geodesic_distances" else key
            mesh_info[out_key] = np.asarray(store[key])

    return fields, mesh_info


def train_test_split_sequence(
    fields: np.ndarray,
    split: "float | int",
    axis: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a field sequence into a train and a test part along the time axis.

    Args:
        fields: Field sequence, e.g. ``(T, H, W)``.
        split: If a float in ``(0, 1)``, the fraction of samples assigned to
            the training part; if an int, the number of training samples.
        axis: Temporal axis to split along (default 0).

    Returns:
        ``(train, test)``: the first ``n_train`` samples along ``axis`` and
        the remainder.
    """
    fields = np.asarray(fields)
    n = fields.shape[axis]

    if isinstance(split, float):
        if not 0.0 < split < 1.0:
            raise ValueError(
                f"float split must be in (0, 1), got {split}"
            )
        n_train = int(round(n * split))
    else:
        n_train = int(split)
        if not 0 < n_train < n:
            raise ValueError(
                f"int split must be in (0, {n}), got {n_train}"
            )

    train = np.take(fields, np.arange(0, n_train), axis=axis)
    test = np.take(fields, np.arange(n_train, n), axis=axis)
    return train, test
