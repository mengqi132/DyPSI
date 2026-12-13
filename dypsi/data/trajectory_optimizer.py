# Core component of DyPSI (NeurIPS 2026).
"""Sequence-level sensor-trajectory optimization against a teacher reconstructor.

Given a ground-truth field sequence of shape ``(T, H, W, C)`` and a
differentiable teacher reconstructor, this module optimises a sensor
trajectory of shape ``(T, k, 2)`` (coordinates in ``(x, y) = (column, row)``
order, grid units) by minimising

    L = L_recon + lambda_gp * L_GP + gamma_dyn * L_dyn

where ``L_recon`` is the teacher's reconstruction error from the interpolated
sensor measurements, ``L_GP`` is a Matern-3/2 Gaussian-process temporal prior
(applied in whitened form via the inverse Cholesky factor of the Gram
matrix), and ``L_dyn`` is a hinge penalty on per-frame velocity and
acceleration. After each gradient step the trajectory is projected onto the
valid domain (grid bounds by default, or a user-supplied constraint such as a
land mask or a car-surface manifold).

The teacher is accessed exclusively through the :class:`ReconstructorAdapter`
protocol; a reference implementation for PhySense
(https://github.com/thuml/PhySense) wraps ``model(z, t, y, x, sensor_values,
sensor_pos)``.
"""

from __future__ import annotations

import gc
from typing import Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from dypsi.diffusion.gp_noise import matern32_gram

try:
    import cv2

    _HAS_CV2 = True
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None
    _HAS_CV2 = False

__all__ = ["ReconstructorAdapter", "TrajectoryOptimizer"]


class ReconstructorAdapter(Protocol):
    """Adapter protocol for differentiable teacher reconstructors.

    Implement this for e.g. PhySense (https://github.com/thuml/PhySense).
    Implementations must keep every operation differentiable w.r.t.
    ``coords`` (through ``sensor_values`` and ``sensor_pos``).
    """

    @property
    def positional_encoding(self) -> torch.Tensor:
        """Positional-encoding field, shape ``(H, W, P)`` or ``(1, H, W, P)``."""
        ...

    def step(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        coords: torch.Tensor,
        sensor_values: torch.Tensor,
        sensor_pos: torch.Tensor,
    ) -> torch.Tensor:
        """One Euler step of the reconstructor's flow/diffusion.

        Args:
            z: Current state, shape ``(B, H, W, C)``.
            t: Normalised step times, shape ``(B,)``.
            coords: Sensor coordinates, shape ``(B, k, 2)`` in ``(x, y)`` order.
            sensor_values: Sensor measurements interpolated from the ground
                truth, shape ``(B, k, C)``.
            sensor_pos: Positional encodings at the sensor locations, shape
                ``(B, k, P)``.

        Returns:
            The vector-field increment ``dz/dt``, same shape as ``z``. Must be
            differentiable w.r.t. ``coords``.
        """
        ...

    def reconstruct(
        self,
        sensor_values: torch.Tensor,
        sensor_coords: torch.Tensor,
        grid_shape: Tuple[int, int],
        num_steps: int = 10,
    ) -> torch.Tensor:
        """Convenience dense reconstruction from sparse sensor readings.

        Integrates the reconstructor from Gaussian noise with ``num_steps``
        Euler steps of :meth:`step`, conditioned on the sparse observations.

        Args:
            sensor_values: Sensor measurements, shape ``(B, k, C)`` (a ``(k,
                C)`` input is treated as a single-sample batch).
            sensor_coords: Sensor coordinates, shape ``(B, k, 2)`` or
                ``(k, 2)`` in ``(x, y)`` order, grid units.
            grid_shape: Dense output grid ``(H, W)``.
            num_steps: Number of Euler integration steps.

        Returns:
            Dense reconstructed field of shape ``(B, H, W, C)``.
        """
        ...


class TrajectoryOptimizer:
    """Offline sequence-level sensor-trajectory optimizer.

    Args:
        reconstructor: Differentiable teacher reconstructor exposing the
            :class:`ReconstructorAdapter` protocol.
        n_sensors: Number of sensors ``k``.
        n_frames: Segment length ``T``.
        lambda_gp: Weight of the GP temporal-prior loss.
        gamma_dyn: Weight of the velocity/acceleration hinge loss.
        v_max: Maximum per-frame sensor speed (grid units); hinge threshold.
        a_max: Maximum per-frame sensor acceleration (grid units).
        gp_length_scale: Matern-3/2 length-scale ``ell`` in frames.
        gp_sigma: Matern-3/2 signal standard deviation.
        n_recon_samples: Number of frames subsampled per iteration for the
            reconstruction loss.
        euler_steps: Number of Euler steps through the reconstructor per
            reconstruction pass (also used by :meth:`evaluate_reconstruction`).
        init_positions: Optional initial sensor layout of shape ``(k, 2)`` in
            ``(x, y)`` order, e.g. from a static pre-optimization. If ``None``
            (and optical flow is unavailable), sensors start on a line across
            the central region of the domain.
        use_gradient_checkpointing: Whether to wrap each Euler step in
            ``torch.utils.checkpoint`` to reduce memory during backprop.
        device: Torch device.
    """

    def __init__(
        self,
        reconstructor: ReconstructorAdapter,
        n_sensors: int,
        n_frames: int,
        lambda_gp: float = 1e-4,
        gamma_dyn: float = 0.1,
        v_max: float = 3.0,
        a_max: float = 1.5,
        gp_length_scale: float = 25.0,
        gp_sigma: float = 10.0,
        n_recon_samples: int = 10,
        euler_steps: int = 10,
        init_positions: "torch.Tensor | None" = None,
        use_gradient_checkpointing: bool = True,
        device: "str | torch.device" = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.n_sensors = n_sensors
        self.n_frames = n_frames

        self.lambda_gp = lambda_gp
        self.gamma_dyn = gamma_dyn
        self.v_max = v_max
        self.a_max = a_max
        self.gp_length_scale = gp_length_scale
        self.gp_sigma = gp_sigma
        self.n_recon_samples = n_recon_samples
        self.euler_steps = euler_steps
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.reconstructor = reconstructor
        # Freeze the teacher: only the trajectory is optimized.
        if hasattr(self.reconstructor, "eval"):
            self.reconstructor.eval()
        if hasattr(self.reconstructor, "parameters"):
            for p in self.reconstructor.parameters():
                p.requires_grad = False

        self._precompute_gp_prior()

        if init_positions is not None:
            init_positions = torch.as_tensor(
                init_positions, dtype=torch.float32, device=self.device
            )
            if init_positions.shape != (n_sensors, 2):
                raise ValueError(
                    f"init_positions must have shape ({n_sensors}, 2), "
                    f"got {tuple(init_positions.shape)}"
                )
        self.init_positions = init_positions

    # ------------------------------------------------------------------ GP --

    def _precompute_gp_prior(self) -> None:
        """Precompute the Matern-3/2 Gram matrix and its whitening factor.

        Builds ``K`` over the frame grid ``t = 0..T-1``, factorises
        ``K = L L^T`` and stores both ``L`` (for prior sampling) and
        ``L_inv = L^{-1}`` (for the whitened GP loss). Falls back to a
        diagonal approximation if the Cholesky factorisation fails.
        """
        t = torch.arange(self.n_frames, dtype=torch.float32)
        gram = matern32_gram(
            t,
            length_scale=self.gp_length_scale,
            signal_var=self.gp_sigma ** 2,
            jitter=1e-4,
        )
        try:
            chol = torch.linalg.cholesky(gram)
            self.gp_chol = chol.to(self.device)
            self.gp_chol_inv = torch.linalg.inv(chol).to(self.device)
        except Exception:
            print("Warning: GP Gram matrix ill-conditioned, using diagonal approximation")
            self.gp_chol = (
                torch.eye(self.n_frames) * self.gp_sigma
            ).to(self.device)
            self.gp_chol_inv = (
                torch.eye(self.n_frames) / self.gp_sigma
            ).to(self.device)

    # ------------------------------------------------------- initialization --

    def _default_initial_positions(self, H: int, W: int) -> torch.Tensor:
        """Line of sensors across the central region of the domain."""
        y_pos = torch.linspace(H * 0.2, H * 0.8, self.n_sensors)
        x_pos = torch.linspace(W * 0.2, W * 0.8, self.n_sensors)
        return torch.stack([x_pos, y_pos], dim=-1).to(self.device)

    def initialize_trajectory(
        self, gt_sequence: torch.Tensor, init_mode: str = "optical_flow"
    ) -> torch.Tensor:
        """Initialise the trajectory for a ground-truth sequence.

        Frame 0 starts at ``init_positions`` (or a default central line). Later
        frames are initialised by advecting the layout with Farneback optical
        flow (``init_mode="optical_flow"``, requires OpenCV). If OpenCV is not
        installed or ``init_mode="gp"``, later frames are instead drawn from
        the Matern-3/2 GP temporal prior (a smooth random walk around the
        initial layout), and a notice is printed on the OpenCV fallback.

        Args:
            gt_sequence: Ground-truth sequence, shape ``(T, H, W, C)``.
            init_mode: ``"optical_flow"`` or ``"gp"``.

        Returns:
            Initial trajectory, shape ``(T, k, 2)``, ``requires_grad=True``.
        """
        T, H, W, _ = gt_sequence.shape
        if T != self.n_frames:
            raise ValueError(
                f"gt_sequence has {T} frames, expected n_frames={self.n_frames}"
            )

        trajectory = torch.zeros(
            T, self.n_sensors, 2, device=self.device, requires_grad=True
        )
        with torch.no_grad():
            if self.init_positions is not None:
                trajectory.data[0] = self.init_positions.clone()
            else:
                trajectory.data[0] = self._default_initial_positions(H, W)

        if init_mode == "optical_flow" and T > 1:
            if _HAS_CV2:
                trajectory = self._optical_flow_init(gt_sequence, trajectory, H, W)
            else:
                print(
                    "OpenCV (cv2) not available: falling back to GP-prior "
                    "sampling for trajectory initialization."
                )
                trajectory = self._gp_prior_init(trajectory, H, W)
        elif init_mode == "gp" and T > 1:
            trajectory = self._gp_prior_init(trajectory, H, W)
        elif init_mode not in ("optical_flow", "gp"):
            raise ValueError(f"Unknown init_mode: {init_mode!r}")

        return trajectory

    def _gp_prior_init(
        self, trajectory: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        """Initialise later frames with a smooth GP-prior random walk,
        anchored at the frame-0 layout and rescaled so the maximum per-frame
        step does not exceed ``v_max / 2``."""
        T, k = self.n_frames, self.n_sensors
        with torch.no_grad():
            xi = torch.randn(T, k, 2, device=self.device)
            disp = torch.einsum("ts,skd->tkd", self.gp_chol, xi)
            disp = disp - disp[0:1]  # anchor frame 0 at the initial layout
            step = torch.norm(disp[1:] - disp[:-1], dim=-1).max()
            max_step = 0.5 * self.v_max
            if step > max_step:
                disp = disp * (max_step / step)
            trajectory.data[1:] = trajectory.data[0:1] + disp[1:]
            trajectory.data[..., 0].clamp_(0.0, float(W - 1))
            trajectory.data[..., 1].clamp_(0.0, float(H - 1))
        return trajectory

    def _optical_flow_init(
        self, gt_sequence: torch.Tensor, trajectory: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        """Advect the frame-0 layout with Farneback optical flow."""
        T = self.n_frames

        def to_uint8(frame: np.ndarray) -> np.ndarray:
            return (
                (frame - frame.min()) / (frame.max() - frame.min() + 1e-8) * 255
            ).astype(np.uint8)

        with torch.no_grad():
            for t in range(1, T):
                prev_frame = gt_sequence[t - 1, :, :, 0].detach().cpu().numpy()
                curr_frame = gt_sequence[t, :, :, 0].detach().cpu().numpy()

                flow = cv2.calcOpticalFlowFarneback(
                    to_uint8(prev_frame),
                    to_uint8(curr_frame),
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0,
                )

                prev_pos = trajectory.data[t - 1].cpu().numpy()
                xs = np.clip(prev_pos[:, 0], 0, W - 1)
                ys = np.clip(prev_pos[:, 1], 0, H - 1)

                x0 = np.floor(xs).astype(int)
                x1 = np.minimum(x0 + 1, W - 1)
                y0 = np.floor(ys).astype(int)
                y1 = np.minimum(y0 + 1, H - 1)
                wx = xs - x0
                wy = ys - y0

                # Bilinear interpolation of the flow field at sensor positions.
                dx = (
                    flow[y0, x0, 0] * (1 - wx) * (1 - wy)
                    + flow[y0, x1, 0] * wx * (1 - wy)
                    + flow[y1, x0, 0] * (1 - wx) * wy
                    + flow[y1, x1, 0] * wx * wy
                )
                dy = (
                    flow[y0, x0, 1] * (1 - wx) * (1 - wy)
                    + flow[y0, x1, 1] * wx * (1 - wy)
                    + flow[y1, x0, 1] * (1 - wx) * wy
                    + flow[y1, x1, 1] * wx * wy
                )

                new_x = np.clip(xs + dx, 0, W - 1)
                new_y = np.clip(ys + dy, 0, H - 1)
                trajectory.data[t] = torch.tensor(
                    np.stack([new_x, new_y], axis=-1),
                    device=self.device,
                    dtype=torch.float32,
                )

        return trajectory

    # ------------------------------------------------------------ sampling --

    def interp2d_batch(
        self, data: torch.Tensor, coords: torch.Tensor
    ) -> torch.Tensor:
        """Bilinear interpolation of ``data`` at ``coords`` via grid_sample.

        Args:
            data: Field batch, shape ``(B, H, W, C)`` (or ``(H, W, C)``).
            coords: Sample coordinates, shape ``(B, k, 2)`` (or ``(k, 2)``) in
                ``(x, y)`` order, grid units.

        Returns:
            Interpolated values, shape ``(B, k, C)``.
        """
        if data.device != coords.device:
            data = data.to(coords.device)

        if data.dim() == 3:
            data = data.unsqueeze(0)
        if coords.dim() == 2:
            coords = coords.unsqueeze(0)

        B, H, W, C = data.shape
        T, k, _ = coords.shape
        assert B == T, f"batch mismatch: data {B} vs coords {T}"

        x = coords[..., 0]
        y = coords[..., 1]
        x_norm = 2.0 * x / (W - 1) - 1.0
        y_norm = 2.0 * y / (H - 1) - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(1)  # (B, 1, k, 2)

        data_perm = data.permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)
        sampled = F.grid_sample(
            data_perm, grid, mode="bilinear", padding_mode="border",
            align_corners=True,
        )
        return sampled.squeeze(2).permute(0, 2, 1)  # (B, k, C)

    def _positional_encoding(self) -> torch.Tensor:
        """Fetch the reconstructor's positional encoding as ``(1, H, W, P)``."""
        pos = self.reconstructor.positional_encoding
        if pos.device != self.device:
            pos = pos.to(self.device)
        if pos.dim() == 3:
            pos = pos.unsqueeze(0)
        return pos

    def _euler_sample(
        self,
        noise: torch.Tensor,
        coords: torch.Tensor,
        sensor_values: torch.Tensor,
        sensor_pos: torch.Tensor,
        n_steps: "int | None" = None,
    ) -> torch.Tensor:
        """Integrate the reconstructor from ``noise`` with Euler steps; each
        step is optionally wrapped in gradient checkpointing."""
        if n_steps is None:
            n_steps = self.euler_steps

        B = noise.shape[0]
        dt = 1.0 / n_steps
        z = noise
        for i in range(n_steps):
            t = torch.ones((B,), device=self.device) * (i / n_steps)

            def step_fn(z_in: torch.Tensor) -> torch.Tensor:
                return self.reconstructor.step(
                    z_in, t, coords, sensor_values, sensor_pos
                )

            if self.use_gradient_checkpointing and torch.is_grad_enabled():
                z = z + torch.utils.checkpoint.checkpoint(
                    step_fn, z, use_reentrant=False
                ) * dt
            else:
                z = z + step_fn(z) * dt
        return z

    # --------------------------------------------------------------- losses --

    def compute_losses(
        self, trajectory: torch.Tensor, gt_sequence: torch.Tensor
    ) -> dict:
        """Compute the reconstruction, GP-prior and dynamics losses.

        Args:
            trajectory: Sensor trajectory, shape ``(T, k, 2)``, differentiable.
            gt_sequence: Ground-truth sequence, shape ``(T, H, W, C)``.

        Returns:
            Dict with keys ``total`` (tensor), ``recon``, ``gp``, ``dyn``,
            ``vel`` and ``acc`` (floats).
        """
        T, H, W, C = gt_sequence.shape
        k = self.n_sensors

        if T <= self.n_recon_samples:
            sample_indices = torch.arange(T)
        else:
            sample_indices = torch.linspace(0, T - 1, self.n_recon_samples).long()

        recon_loss = torch.zeros((), device=self.device)
        pos_encoded = self._positional_encoding()

        for idx in sample_indices:
            t = idx.item()
            frame = gt_sequence[t : t + 1]
            coords_t = trajectory[t : t + 1]

            sensor_val = self.interp2d_batch(frame, coords_t)
            sensor_pos = self.interp2d_batch(pos_encoded, coords_t)

            noise = torch.randn_like(frame)
            pred = self._euler_sample(noise, coords_t, sensor_val, sensor_pos)
            recon_loss = recon_loss + F.mse_loss(pred, frame)

            del pred, noise, sensor_val, sensor_pos, frame
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        recon_loss = recon_loss / len(sample_indices)

        # Matern-3/2 GP temporal prior, whitened by L^{-1}.
        gp_loss = torch.zeros((), device=self.device)
        for i in range(k):
            for dim in range(2):
                s = trajectory[:, i, dim]
                s_centered = s - s.mean()
                normalized = self.gp_chol_inv @ s_centered
                gp_loss = gp_loss + 0.5 * torch.sum(normalized ** 2)
        gp_loss = gp_loss / (k * 2)

        # Velocity / acceleration hinge constraints.
        vel_loss = torch.zeros((), device=self.device)
        acc_loss = torch.zeros((), device=self.device)
        if T > 1:
            vel = trajectory[1:] - trajectory[:-1]
            speed = torch.norm(vel, dim=-1)
            diag = float(np.hypot(H, W))
            vel_violation = F.relu((speed - self.v_max) / diag) ** 2
            vel_loss = vel_violation.sum() / ((T - 1) * k)

            if T > 2:
                acc = vel[1:] - vel[:-1]
                acc_mag = torch.norm(acc, dim=-1)
                acc_violation = F.relu((acc_mag - self.a_max) / diag) ** 2
                acc_loss = acc_violation.sum() / ((T - 2) * k)

        dyn_loss = vel_loss + acc_loss
        total_loss = (
            recon_loss + self.lambda_gp * gp_loss + self.gamma_dyn * dyn_loss
        )

        return {
            "total": total_loss,
            "recon": recon_loss.item(),
            "gp": gp_loss.item(),
            "dyn": dyn_loss.item(),
            "vel": vel_loss.item(),
            "acc": acc_loss.item(),
        }

    # ----------------------------------------------------------- optimize --

    def optimize(
        self,
        gt_sequence: torch.Tensor,
        n_iterations: int = 500,
        lr: float = 0.01,
        domain_constraint: "Callable[[torch.Tensor], torch.Tensor] | None" = None,
    ) -> Tuple[torch.Tensor, list]:
        """Run the trajectory optimization loop.

        Args:
            gt_sequence: Ground-truth sequence, shape ``(T, H, W, C)``.
            n_iterations: Number of Adam iterations.
            lr: Initial learning rate (cosine-annealed to ``0.1 * lr``).
            domain_constraint: Optional projection applied to the trajectory
                after each gradient step, e.g. an SST land mask or a
                car-surface constraint. Receives and returns a ``(T, k, 2)``
                tensor. By default the trajectory is clamped to the grid
                bounds.

        Returns:
            ``(best_trajectory, history)`` where ``best_trajectory`` has shape
            ``(T, k, 2)`` (detached; the iterate with the lowest reconstruction
            loss) and ``history`` is a list of per-iteration loss dicts.
        """
        gt_sequence = gt_sequence.to(self.device)
        T, H, W, _ = gt_sequence.shape

        trajectory = self.initialize_trajectory(gt_sequence, "optical_flow")

        optimizer = torch.optim.Adam([trajectory], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, n_iterations, eta_min=lr * 0.1
        )

        history: List[Dict[str, float]] = []
        best_recon = float("inf")
        best_traj: Optional[torch.Tensor] = None

        try:
            from tqdm import tqdm

            iterator = tqdm(range(n_iterations), desc="Optimizing sensor trajectory")
        except ImportError:  # pragma: no cover
            iterator = range(n_iterations)

        for it in iterator:
            if it > 0 and it % 10 == 0 and self.device.type == "cuda":
                torch.cuda.empty_cache()
                gc.collect()

            optimizer.zero_grad()
            try:
                losses = self.compute_losses(trajectory, gt_sequence)
                loss = losses["total"]

                if torch.isnan(loss):
                    print(f"Warning: NaN loss at iteration {it}, skipping step")
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_([trajectory], max_norm=1.0)
                optimizer.step()
                scheduler.step()

                # Project onto the valid domain.
                with torch.no_grad():
                    if domain_constraint is not None:
                        trajectory.data.copy_(domain_constraint(trajectory.data))
                    else:
                        trajectory.data[..., 0].clamp_(0.0, float(W - 1))
                        trajectory.data[..., 1].clamp_(0.0, float(H - 1))

                history.append(
                    {
                        "total": losses["total"].item(),
                        "recon": losses["recon"],
                        "gp": losses["gp"],
                        "dyn": losses["dyn"],
                        "vel": losses["vel"],
                        "acc": losses["acc"],
                    }
                )

                if losses["recon"] < best_recon:
                    best_recon = losses["recon"]
                    best_traj = trajectory.detach().clone()

            except RuntimeError as e:
                if "out of memory" in str(e) and self.device.type == "cuda":
                    print(
                        f"Warning: CUDA out of memory at iteration {it}, "
                        "clearing cache and retrying"
                    )
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
                raise

        final_traj = best_traj if best_traj is not None else trajectory.detach()
        return final_traj, history

    # ----------------------------------------------------------- evaluation --

    @torch.no_grad()
    def evaluate_reconstruction(
        self,
        trajectory: torch.Tensor,
        gt_sequence: torch.Tensor,
        n_eval_frames: int = 20,
    ) -> dict:
        """Evaluate the teacher's reconstruction MSE along a trajectory.

        Args:
            trajectory: Sensor trajectory, shape ``(T, k, 2)``.
            gt_sequence: Ground-truth sequence, shape ``(T, H, W, C)``.
            n_eval_frames: Number of frames (evenly spaced) to evaluate.

        Returns:
            Dict with key ``mse``: the mean reconstruction MSE over the
            evaluated frames.
        """
        gt_sequence = gt_sequence.to(self.device)
        T = gt_sequence.shape[0]
        eval_indices = torch.linspace(0, T - 1, min(n_eval_frames, T)).long()
        pos_encoded = self._positional_encoding()

        total_mse = 0.0
        for idx in eval_indices:
            t = idx.item()
            frame = gt_sequence[t : t + 1]
            coords_t = trajectory[t : t + 1].to(self.device)

            sensor_val = self.interp2d_batch(frame, coords_t)
            sensor_pos = self.interp2d_batch(pos_encoded, coords_t)

            noise = torch.randn_like(frame)
            pred = self._euler_sample(noise, coords_t, sensor_val, sensor_pos)
            total_mse += F.mse_loss(pred, frame).item()
            del pred, noise

        return {"mse": total_mse / len(eval_indices)}
