"""
environment/state_builder.py
============================
Observation State Vector Builder.

Constructs a unified, flat, and normalized observation vector for the RL policy.
State components:
  - UAV coordinates & velocities (3-D position + vx/vy/vz)
  - UAV battery status (normalized charge remaining)
  - User queue lengths
  - Channel conditions (gain values between each UAV and UEs)
  - MEC server resource state (available CPU)
  - Perception loads (estimated inference resource requirements)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class StateBuilderConfig:
    """Feature flags for observation construction."""

    include_uav_position: bool = True
    include_uav_battery: bool = True
    include_channel_state: bool = True
    include_task_queue: bool = True
    include_cpu_budget: bool = True
    include_perception_load: bool = True
    normalize: bool = True
    area_size: tuple = (1000.0, 1000.0)
    altitude_range: tuple = (50.0, 150.0)
    max_speed: float = 20.0
    max_queue_length: int = 50
    total_mec_cpu_ghz: float = 20.0


class StateBuilder:
    """Builds and scales observation arrays for RL input."""

    def __init__(self, config: StateBuilderConfig, num_uavs: int, num_users: int) -> None:
        self.config = config
        self.num_uavs = num_uavs
        self.num_users = num_users
        logger.info("StateBuilder initialized. Normalize=%s", config.normalize)

    def build_state(
        self,
        uav_positions: np.ndarray,
        uav_velocities: np.ndarray,
        uav_batteries: np.ndarray,
        channel_gains: np.ndarray,
        queue_lengths: np.ndarray,
        remaining_cpu: float,
        perception_cpu_load: float,
    ) -> np.ndarray:
        """Assemble variables into a flattened 1-D numpy array."""
        components = []

        if self.config.include_uav_position:
            pos_norm = uav_positions.copy()
            pos_norm[:, 0] /= self.config.area_size[0]
            pos_norm[:, 1] /= self.config.area_size[1]
            pos_norm[:, 2] /= max(self.config.altitude_range[1], 1.0)
            vel_norm = uav_velocities / max(self.config.max_speed, 1.0)
            components.append(pos_norm.flatten())
            components.append(vel_norm.flatten())

        if self.config.include_uav_battery:
            components.append(np.clip(uav_batteries, 0.0, 1.0))

        if self.config.include_channel_state:
            gains = channel_gains.flatten()
            log_gains = np.log10(np.clip(gains, 1e-30, None))
            log_gains = np.clip(log_gains / 10.0, -1.0, 1.0)
            components.append(log_gains.astype(np.float32))

        if self.config.include_task_queue:
            ql = queue_lengths / max(self.config.max_queue_length, 1)
            components.append(np.clip(ql, 0.0, 1.0))

        if self.config.include_cpu_budget:
            cpu_norm = remaining_cpu / max(self.config.total_mec_cpu_ghz, 1.0)
            components.append(np.array([np.clip(cpu_norm, 0.0, 1.0)], dtype=np.float32))

        if self.config.include_perception_load:
            perc_norm = perception_cpu_load / max(self.config.total_mec_cpu_ghz, 1.0)
            components.append(np.array([np.clip(perc_norm, 0.0, 1.0)], dtype=np.float32))

        obs = np.concatenate(components, axis=0)

        if self.config.normalize:
            obs = self._normalize_obs(obs)

        return obs.astype(np.float32)

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Map observation to [-1, 1] via affine scaling from [0, 1] or direct clip."""
        return np.clip(obs * 2.0 - 1.0, -1.0, 1.0)
