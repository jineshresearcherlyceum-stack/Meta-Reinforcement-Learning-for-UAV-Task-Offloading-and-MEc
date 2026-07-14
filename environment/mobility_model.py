"""
environment/mobility_model.py
==============================
UAV 3-D Mobility Model.

Overview
--------
This module models the movement of UAVs in 3-D space.
It supports multiple mobility patterns:
  - Random Waypoint (RWP)
  - Gauss-Markov Mobility Model (GMMM)
  - Reference Point Group Mobility (RPGM)
  - Direct Action-Driven Mobility (where UAV velocity is directly set by the RL controller actions).

In the primary RL training setup, the action-driven mobility is used: the agent outputs velocity commands
(vx, vy, vz) which are capped, scaled, and applied to update the UAV's 3-D coordinates (x, y, z).
This model ensures physical constraints (boundaries of the area, minimum/maximum altitude, and maximum speeds)
are enforced at each time step.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass
class Position3D:
    """Represents a position in 3-D space.

    Attributes
    ----------
    x : float
        X-coordinate in meters.
    y : float
        Y-coordinate in meters.
    z : float
        Z-coordinate (altitude) in meters.
    """

    x: float
    y: float
    z: float

    def to_array(self) -> np.ndarray:
        """Return position as a numpy array."""
        return np.array([self.x, self.y, self.z], dtype=np.float32)


# ---------------------------------------------------------------------------
# Mobility Models
# ---------------------------------------------------------------------------


class MobilityModel:
    """Tracks and updates the 3-D positions of UAVs and ground nodes.

    Parameters
    ----------
    num_nodes : int
        Number of moving entities.
    area_size : Tuple[float, float]
        Bounds of the simulation space [x_max, y_max].
    altitude_range : Optional[Tuple[float, float]]
        Bounds of the flight altitude [z_min, z_max] (applicable only for UAVs).
    max_speed : float
        Maximum allowable speed in m/s.
    rng : Optional[np.random.Generator]
        Shared RNG instance.
    """

    def __init__(
        self,
        num_nodes: int,
        area_size: Tuple[float, float] = (1000.0, 1000.0),
        altitude_range: Optional[Tuple[float, float]] = (50.0, 150.0),
        max_speed: float = 20.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.num_nodes = num_nodes
        self.area_size = area_size
        self.altitude_range = altitude_range
        self.max_speed = max_speed
        self._rng = rng or np.random.default_rng()

        self._positions: np.ndarray = np.zeros((num_nodes, 3), dtype=np.float32)
        self._velocities: np.ndarray = np.zeros((num_nodes, 3), dtype=np.float32)

        logger.info(
            "MobilityModel | num_nodes=%d | max_speed=%.1f m/s",
            num_nodes,
            max_speed,
        )

    def reset(self, initial_positions: Optional[np.ndarray] = None) -> np.ndarray:
        """Reset positions to initial values or sample randomly.

        Parameters
        ----------
        initial_positions : Optional[np.ndarray]
            Array of shape (num_nodes, 3). If None, positions are sampled randomly within limits.

        Returns
        -------
        np.ndarray
            Initialised positions of shape (num_nodes, 3).
        """
        if initial_positions is not None:
            assert initial_positions.shape == (self.num_nodes, 3)
            self._positions = initial_positions.copy().astype(np.float32)
        else:
            # Sample random positions
            self._positions[:, 0] = self._rng.uniform(0, self.area_size[0], self.num_nodes)
            self._positions[:, 1] = self._rng.uniform(0, self.area_size[1], self.num_nodes)
            if self.altitude_range is not None:
                self._positions[:, 2] = self._rng.uniform(
                    self.altitude_range[0], self.altitude_range[1], self.num_nodes
                )
            else:
                self._positions[:, 2] = 0.0

        self._velocities.fill(0.0)
        return self._positions.copy()

    def update(self, velocity_commands: np.ndarray, dt: float = 1.0) -> np.ndarray:
        """Apply velocity commands to update the positions, subject to boundaries.

        Parameters
        ----------
        velocity_commands : np.ndarray
            Commanded velocities of shape (num_nodes, 3) in m/s.
        dt : float
            Time step duration in seconds.

        Returns
        -------
        np.ndarray
            New positions of shape (num_nodes, 3).
        """
        # Clip velocities to maximum speed
        speeds = np.linalg.norm(velocity_commands, axis=1, keepdims=True)
        clipped_velocities = np.where(
            speeds > self.max_speed,
            (velocity_commands / (speeds + 1e-8)) * self.max_speed,
            velocity_commands,
        )

        self._velocities = clipped_velocities
        new_positions = self._positions + self._velocities * dt

        # Boundary enforcement
        new_positions[:, 0] = np.clip(new_positions[:, 0], 0, self.area_size[0])
        new_positions[:, 1] = np.clip(new_positions[:, 1], 0, self.area_size[1])

        if self.altitude_range is not None:
            new_positions[:, 2] = np.clip(
                new_positions[:, 2], self.altitude_range[0], self.altitude_range[1]
            )
        else:
            new_positions[:, 2] = 0.0

        self._positions = new_positions
        return self._positions.copy()

    @property
    def positions(self) -> np.ndarray:
        """Current positions of all nodes."""
        return self._positions.copy()

    @property
    def velocities(self) -> np.ndarray:
        """Current velocities of all nodes."""
        return self._velocities.copy()
