"""Data components of DyPSI: Sensor Position Fields, offline sensor-trajectory
optimization, joint field+SPF latent construction, and benchmark loaders."""

from dypsi.data.spf import build_spf, build_spf_sequence, topk_readout
from dypsi.data.trajectory_optimizer import ReconstructorAdapter, TrajectoryOptimizer
from dypsi.data.joint_dataset import build_joint_cores, JointCoreDataset
from dypsi.data.datasets import (
    load_turbulent_flow,
    load_sea_temperature,
    load_car_aerodynamics,
    train_test_split_sequence,
)

__all__ = [
    "build_spf",
    "build_spf_sequence",
    "topk_readout",
    "ReconstructorAdapter",
    "TrajectoryOptimizer",
    "build_joint_cores",
    "JointCoreDataset",
    "load_turbulent_flow",
    "load_sea_temperature",
    "load_car_aerodynamics",
    "train_test_split_sequence",
]
