"""
environment/reward_function.py
==============================
Reward Function Formulation.

Research Formulation
--------------------
This module calculates the scalar reward signal at each step, mapping multi-objective goals
into a unified utility. The reward function combines:
  1. **Latency Penalty (Uplink + Processing)**: Negative of average/sum task delay.
  2. **Energy Consumption Penalty (UAV Propulsion + Communication)**: Penalises high energy draw.
  3. **Fairness Index (Jain's Fairness)**: Ensures that offloading is shared equitably among UEs.
  4. **Perception Quality Reward**: Positive reward based on mean confidence of detection.
  5. **Queue Overflow / Expired Task Penalty**: Severe penalty when tasks are dropped.

The aggregate reward is formulated as:
    R_t = w_l * R_latency + w_e * R_energy + w_f * R_fairness + w_p * R_perception + w_o * R_overflow
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RewardWeights:
    """Weights for the composite reward function."""

    latency: float = 1.0
    energy: float = 0.5
    fairness: float = 0.3
    detection_accuracy: float = 0.7
    queue_overflow: float = 2.0


class RewardFunction:
    """Calculates composite reward for the UAV-MEC environment."""

    def __init__(
        self,
        weights: RewardWeights,
        max_reward: float = 10.0,
        min_reward: float = -10.0,
    ) -> None:
        self.weights = weights
        self.max_reward = max_reward
        self.min_reward = min_reward
        logger.info("RewardFunction initialised with weights: %s", weights)

    def compute(
        self,
        latencies: np.ndarray,
        energies: np.ndarray,
        queue_overflows: int,
        expired_tasks: int,
        detection_confidence: float,
        **kwargs: Any,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate the overall scalar reward signal.

        Latency term (manuscript): R_lat = -mean(T_k / T_max)
        Energy term: R_eng = -mean(E_i / E_max)
        Fairness: Jain's index on inverse latencies (higher when balanced)
        Perception: mean detection confidence in [0, 1]
        Overflow: -(N_overflow + N_expired)
        """
        latencies_arr = np.asarray(latencies, dtype=np.float64)
        energies_arr = np.asarray(energies, dtype=np.float64)

        if latencies_arr.size > 0:
            latency_scale = float(
                kwargs.get("latency_normalizer", max(float(np.max(latencies_arr)), 1.0))
            )
            r_latency = -float(np.mean(latencies_arr / latency_scale))
        else:
            r_latency = 0.0

        if energies_arr.size > 0:
            energy_scale = float(
                kwargs.get("energy_normalizer", max(float(np.max(energies_arr)), 1.0))
            )
            r_energy = -float(np.mean(energies_arr / energy_scale))
        else:
            r_energy = 0.0

        if latencies_arr.size > 0:
            inv_lat = 1.0 / (latencies_arr + 1e-6)
            r_fairness = self._compute_jains_fairness(inv_lat)
        else:
            r_fairness = 1.0

        r_perception = float(np.clip(float(detection_confidence), 0.0, 1.0))
        overflow_penalty_scale = float(kwargs.get("overflow_penalty_scale", 1.0))
        r_overflow = -float((queue_overflows + expired_tasks) * overflow_penalty_scale)

        unclipped_reward = (
            self.weights.latency * r_latency
            + self.weights.energy * r_energy
            + self.weights.fairness * r_fairness
            + self.weights.detection_accuracy * r_perception
            + self.weights.queue_overflow * r_overflow
        )

        reward = float(np.clip(unclipped_reward, self.min_reward, self.max_reward))

        components = {
            "r_latency": r_latency,
            "r_energy": r_energy,
            "r_fairness": r_fairness,
            "r_perception": r_perception,
            "r_overflow": r_overflow,
            "reward_unclipped": unclipped_reward,
        }

        return reward, components

    def _compute_jains_fairness(self, values: np.ndarray) -> float:
        """
        Jain's Fairness Index: J = (Σ x_i)² / (N · Σ x_i²)

        Returns value in [0, 1] where 1 is perfectly fair.
        """
        if len(values) == 0:
            return 1.0
        sum_vals = np.sum(values)
        if sum_vals == 0:
            return 0.0
        sum_sq = np.sum(values ** 2)
        n = len(values)
        return float((sum_vals ** 2) / (n * sum_sq + 1e-8))
