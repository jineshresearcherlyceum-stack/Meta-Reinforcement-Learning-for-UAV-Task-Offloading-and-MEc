"""
environment/energy_model.py
============================
UAV energy consumption model.

The implementation follows the manuscript formulation:
  - Propulsion energy uses the rotary-wing power model.
  - Communication energy uses the transmit-power times slot-duration model.
  - Computation energy uses the CMOS model E_comp = κ f^3 n_cycles when local
    computation is present.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EnergyBreakdown:
    """Per-UAV energy consumption breakdown for one time slot."""

    propulsion_j: float = 0.0
    communication_j: float = 0.0
    computation_j: float = 0.0
    total_j: float = 0.0
    battery_remaining_j: float = 0.0
    is_depleted: bool = False


class PropulsionModel:
    """Rotary-wing UAV propulsion power model."""

    def __init__(
        self,
        hover_power_w: float = 100.0,
        max_speed: float = 20.0,
        blade_tip_speed: float = 120.0,
        induced_velocity_hover: float = 4.03,
        fuselage_drag_ratio: float = 0.6,
        air_density: float = 1.225,
        rotor_solidity: float = 0.05,
        rotor_disc_area: float = 0.503,
    ) -> None:
        self.P0 = 0.4 * hover_power_w
        self.Pi = 0.6 * hover_power_w
        self.Utip = float(blade_tip_speed)
        self.vi = float(induced_velocity_hover)
        self.d0 = float(fuselage_drag_ratio)
        self.rho = float(air_density)
        self.s = float(rotor_solidity)
        self.A = float(rotor_disc_area)
        self.max_speed = float(max_speed)
        logger.info(
            "PropulsionModel | P0=%.1f W | Pi=%.1f W | Utip=%.1f m/s | vi=%.2f m/s",
            self.P0,
            self.Pi,
            self.Utip,
            self.vi,
        )

    def compute_power(self, velocity_mps: float) -> float:
        """Compute propulsion power using the manuscript's rotary-wing formula."""
        v = float(np.clip(velocity_mps, 0.0, self.max_speed))
        v2 = v * v
        v4 = v2 * v2

        p_profile = self.P0 * (1.0 + 3.0 * v2 / (self.Utip ** 2))
        inner_radical = np.sqrt(max(1.0 + v4 / (4.0 * self.vi ** 4), 0.0)) - v2 / (2.0 * self.vi ** 2)
        inner_radical = max(inner_radical, 0.0)
        p_induced = self.Pi * np.sqrt(inner_radical)
        p_parasite = 0.5 * self.d0 * self.rho * self.s * self.A * (v ** 3)
        return float(p_profile + p_induced + p_parasite)


class CommunicationEnergyModel:
    """Communication energy consumption model."""

    def __init__(self, tx_power_w: float = 0.5, slot_duration_s: float = 1.0) -> None:
        self.tx_power_w = float(tx_power_w)
        self.slot_duration_s = float(slot_duration_s)
        logger.info("CommunicationEnergyModel | P_tx=%.2f W", self.tx_power_w)

    def compute(self) -> float:
        """Compute communication energy per slot in Joules."""
        return float(self.tx_power_w * self.slot_duration_s)


class ComputationEnergyModel:
    """Local computation energy model for UE tasks."""

    def __init__(self, kappa: float = 1.0e-28) -> None:
        self.kappa = float(kappa)
        logger.info("ComputationEnergyModel | kappa=%.2e", self.kappa)

    def compute(self, cpu_freq_hz: float, cpu_cycles: float) -> float:
        """Compute local computation energy in Joules."""
        return float(self.kappa * (float(cpu_freq_hz) ** 3) * float(cpu_cycles))


class EnergyModel:
    """Aggregated energy model for all UAVs."""

    def __init__(
        self,
        num_uavs: int,
        battery_capacity_wh: float = 500.0,
        slot_duration_s: float = 1.0,
        hover_power_w: float = 100.0,
        tx_power_w: float = 0.5,
        kappa: float = 1.0e-28,
        min_battery_ratio: float = 0.05,
    ) -> None:
        self.num_uavs = int(num_uavs)
        self.slot_duration_s = float(slot_duration_s)
        self.battery_capacity_j = float(battery_capacity_wh) * 3600.0
        self.min_battery_j = float(min_battery_ratio) * self.battery_capacity_j

        self._propulsion_model = PropulsionModel(hover_power_w)
        self._comm_model = CommunicationEnergyModel(tx_power_w, slot_duration_s)
        self._comp_model = ComputationEnergyModel(kappa)
        self._battery_levels_j = np.full(self.num_uavs, self.battery_capacity_j, dtype=np.float32)

        logger.info(
            "EnergyModel | %d UAVs | battery=%.1f Wh (%.0f J)",
            self.num_uavs,
            battery_capacity_wh,
            self.battery_capacity_j,
        )

    def reset(self) -> np.ndarray:
        """Reset all UAV batteries to full capacity."""
        self._battery_levels_j = np.full(self.num_uavs, self.battery_capacity_j, dtype=np.float32)
        logger.debug("EnergyModel reset. All batteries at %.0f J.", self.battery_capacity_j)
        return self._battery_levels_j.copy()

    def step(
        self,
        uav_velocities: np.ndarray,
        tx_active: np.ndarray,
        computation_cpu_freq_hz: Optional[np.ndarray] = None,
        computation_cycles: Optional[np.ndarray] = None,
    ) -> List[EnergyBreakdown]:
        """Compute energy consumed this slot and deduct it from the battery."""
        uav_velocities = np.asarray(uav_velocities, dtype=np.float32)
        tx_active = np.asarray(tx_active, dtype=bool)
        if uav_velocities.ndim == 1:
            uav_velocities = uav_velocities.reshape(-1)
        if tx_active.ndim == 0:
            tx_active = np.array([bool(tx_active)], dtype=bool)
        if uav_velocities.shape[0] != self.num_uavs:
            raise ValueError("uav_velocities length does not match num_uavs")
        if tx_active.shape[0] != self.num_uavs:
            raise ValueError("tx_active length does not match num_uavs")

        breakdowns: List[EnergyBreakdown] = []
        comm_energy_j = self._comm_model.compute()

        if computation_cpu_freq_hz is None:
            computation_cpu_freq_hz = np.zeros(self.num_uavs, dtype=np.float32)
        if computation_cycles is None:
            computation_cycles = np.zeros(self.num_uavs, dtype=np.float32)

        computation_cpu_freq_hz = np.asarray(computation_cpu_freq_hz, dtype=np.float32)
        computation_cycles = np.asarray(computation_cycles, dtype=np.float32)

        for i in range(self.num_uavs):
            speed = float(np.linalg.norm(uav_velocities[i]) if uav_velocities.ndim > 1 else uav_velocities[i])
            prop_power = self._propulsion_model.compute_power(speed)
            prop_energy_j = prop_power * self.slot_duration_s
            tx_energy_j = comm_energy_j if bool(tx_active[i]) else 0.0
            comp_energy_j = self._comp_model.compute(
                float(computation_cpu_freq_hz[i]),
                float(computation_cycles[i]),
            )
            total_j = prop_energy_j + tx_energy_j + comp_energy_j

            self._battery_levels_j[i] = max(self._battery_levels_j[i] - total_j, 0.0)
            breakdowns.append(
                EnergyBreakdown(
                    propulsion_j=prop_energy_j,
                    communication_j=tx_energy_j,
                    computation_j=comp_energy_j,
                    total_j=total_j,
                    battery_remaining_j=float(self._battery_levels_j[i]),
                    is_depleted=bool(self._battery_levels_j[i] < self.min_battery_j),
                )
            )

        return breakdowns

    @property
    def battery_levels(self) -> np.ndarray:
        """Current battery levels in Joules."""
        return self._battery_levels_j.copy()

    @property
    def battery_ratios(self) -> np.ndarray:
        """Battery levels normalized to [0, 1]."""
        return self._battery_levels_j / self.battery_capacity_j

    def any_depleted(self) -> bool:
        """Return True if any battery fell below the depletion threshold."""
        return bool(np.any(self._battery_levels_j < self.min_battery_j))
