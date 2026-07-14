"""
environment/channel_model.py
=============================
Wireless channel model for UAV-to-ground and UAV-to-MEC communication.

The implementation follows the manuscript-style air-to-ground channel model:
  - LoS probability uses the sigmoid form from the paper.
  - Path loss is computed as a weighted LoS/NLoS average.
  - Shannon capacity is used for the achievable data rate.
  - Nakagami-m fading is retained as a lightweight small-scale variation term.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import nakagami

logger = logging.getLogger(__name__)


@dataclass
class ChannelState:
    """Channel snapshot for all UAV-node links at a time slot."""

    channel_gains: np.ndarray
    snr_db: np.ndarray
    data_rates_mbps: np.ndarray
    los_prob: np.ndarray
    time_slot: int = 0


class LoSProbabilityModel:
    """Compute LoS probability using the paper's sigmoid formulation."""

    ENV_COEFFICIENTS: Dict[str, Tuple[float, float]] = {
        "suburban": (4.88, 0.43),
        "urban": (9.61, 0.16),
        "dense_urban": (12.08, 0.11),
        "highrise": (27.23, 0.08),
    }

    def __init__(self, environment: str = "urban") -> None:
        self.environment = environment
        self.a, self.b = self.ENV_COEFFICIENTS.get(environment, (9.61, 0.16))
        logger.info("LoSProbabilityModel | env=%s | a=%.2f b=%.2f", environment, self.a, self.b)

    def compute(self, elevation_angle_deg: float) -> float:
        """Compute the LoS probability for a given elevation angle."""
        angle = float(np.clip(elevation_angle_deg, 0.0, 90.0))
        p_los = 1.0 / (1.0 + self.a * np.exp(-self.b * (angle - self.a)))
        return float(np.clip(p_los, 0.0, 1.0))


class PathLossModel:
    """Average path loss combining LoS and NLoS components."""

    SPEED_OF_LIGHT: float = 3.0e8

    def __init__(
        self,
        carrier_frequency: float = 2.0e9,
        eta_los_db: float = 1.0,
        eta_nlos_db: float = 20.0,
        environment: str = "urban",
        path_loss_exponent: float = 2.0,
    ) -> None:
        self.carrier_frequency = float(carrier_frequency)
        self.eta_los_db = eta_los_db
        self.eta_nlos_db = eta_nlos_db
        self.path_loss_exponent = path_loss_exponent
        self.los_model = LoSProbabilityModel(environment)
        logger.info(
            "PathLossModel | f=%.2e Hz | eta_los=%.1f dB | eta_nlos=%.1f dB | exponent=%.2f",
            self.carrier_frequency,
            eta_los_db,
            eta_nlos_db,
            path_loss_exponent,
        )

    def compute(self, distance_m: float, elevation_deg: float) -> float:
        """Compute average path loss in dB for one UAV-node link."""
        distance_m = max(float(distance_m), 1.0)
        fspl_db = (
            10.0 * self.path_loss_exponent * np.log10(distance_m)
            + 20.0 * np.log10(self.carrier_frequency)
            + 20.0 * np.log10(4.0 * np.pi / self.SPEED_OF_LIGHT)
        )
        pl_los_db = fspl_db + self.eta_los_db
        pl_nlos_db = fspl_db + self.eta_nlos_db
        p_los = self.los_model.compute(elevation_deg)
        return float(p_los * pl_los_db + (1.0 - p_los) * pl_nlos_db)


class FadingModel:
    """Nakagami-m small-scale fading model."""

    def __init__(self, m_param: float = 2.0, rng: Optional[np.random.Generator] = None) -> None:
        self.m_param = float(m_param)
        self._rng = rng or np.random.default_rng()
        logger.info("FadingModel | Nakagami-m=%.1f", self.m_param)

    def sample(self, shape: Tuple[int, ...]) -> np.ndarray:
        """Sample Nakagami-m fading amplitudes."""
        nu = self.m_param
        scale = np.sqrt(1.0 / nu)
        seed = int(self._rng.integers(0, 2**31))
        amplitude = nakagami.rvs(nu=nu, scale=scale, size=shape, random_state=seed)
        return np.asarray(amplitude, dtype=np.float32)


class ChannelModel:
    """Unified air-to-ground channel model for the UAV-MEC environment."""

    def __init__(
        self,
        num_uavs: int,
        num_nodes: int,
        bandwidth: float = 10.0e6,
        noise_power_dbm: float = -174.0,
        carrier_frequency: float = 2.0e9,
        environment: str = "urban",
        nakagami_m: float = 2.0,
        max_tx_power_dbm: float = 30.0,
        path_loss_exponent: float = 2.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.num_uavs = int(num_uavs)
        self.num_nodes = int(num_nodes)
        self.bandwidth = float(bandwidth)
        self.noise_power_dbm = float(noise_power_dbm)
        self.max_tx_power_dbm = float(max_tx_power_dbm)
        self._rng = rng or np.random.default_rng()

        self._path_loss_model = PathLossModel(
            carrier_frequency=carrier_frequency,
            environment=environment,
            path_loss_exponent=path_loss_exponent,
        )
        self._fading_model = FadingModel(m_param=nakagami_m, rng=self._rng)
        self._current_state: Optional[ChannelState] = None

        logger.info(
            "ChannelModel | %d UAVs -> %d nodes | BW=%.1e Hz",
            self.num_uavs,
            self.num_nodes,
            self.bandwidth,
        )

    def reset(self, uav_positions: np.ndarray, node_positions: np.ndarray) -> ChannelState:
        """Initialize the channel state at the start of an episode."""
        state = self._compute_state(uav_positions, node_positions, time_slot=0)
        self._current_state = state
        return state

    def update(
        self,
        uav_positions: np.ndarray,
        node_positions: np.ndarray,
        time_slot: int,
    ) -> ChannelState:
        """Recompute the channel state for the current time slot."""
        state = self._compute_state(uav_positions, node_positions, time_slot)
        self._current_state = state
        return state

    def compute_data_rate(self, channel_gain: float, tx_power_dbm: float) -> float:
        """Compute the Shannon capacity for one link in Mbps."""
        tx_power_w = 10.0 ** ((float(tx_power_dbm) - 30.0) / 10.0)
        noise_psd_w_per_hz = 10.0 ** ((self.noise_power_dbm - 30.0) / 10.0)
        noise_w = noise_psd_w_per_hz * self.bandwidth
        snr = (tx_power_w * max(float(channel_gain), 1e-30)) / (noise_w + 1e-30)
        rate_bps = self.bandwidth * np.log2(1.0 + snr)
        return float(rate_bps / 1.0e6)

    def _compute_state(
        self,
        uav_positions: np.ndarray,
        node_positions: np.ndarray,
        time_slot: int,
    ) -> ChannelState:
        """Compute channel gain, SNR, data-rate, and LoS probability matrices."""
        uav_positions = np.asarray(uav_positions, dtype=np.float32)
        node_positions = np.asarray(node_positions, dtype=np.float32)

        if uav_positions.ndim != 2 or uav_positions.shape[1] != 3:
            raise ValueError("uav_positions must have shape (num_uavs, 3)")
        if node_positions.ndim != 2 or node_positions.shape[1] != 3:
            raise ValueError("node_positions must have shape (num_nodes, 3)")
        if uav_positions.shape[0] != self.num_uavs:
            raise ValueError("uav_positions row count does not match num_uavs")
        if node_positions.shape[0] != self.num_nodes:
            raise ValueError("node_positions row count does not match num_nodes")

        channel_gains = np.zeros((self.num_uavs, self.num_nodes), dtype=np.float32)
        snr_db_matrix = np.zeros((self.num_uavs, self.num_nodes), dtype=np.float32)
        data_rates = np.zeros((self.num_uavs, self.num_nodes), dtype=np.float32)
        los_prob_matrix = np.zeros((self.num_uavs, self.num_nodes), dtype=np.float32)

        fading_amplitudes = self._fading_model.sample((self.num_uavs, self.num_nodes))

        for i in range(self.num_uavs):
            uav_pos = uav_positions[i]
            for j in range(self.num_nodes):
                node_pos = node_positions[j]
                delta = uav_pos - node_pos
                distance_3d = float(np.linalg.norm(delta) + 1e-6)
                horiz_dist = float(np.linalg.norm(delta[:2]) + 1e-6)
                elevation_deg = float(np.degrees(np.arctan2(abs(delta[2]), horiz_dist)))
                elevation_deg = float(np.clip(elevation_deg, 0.0, 90.0))

                p_los = self._path_loss_model.los_model.compute(elevation_deg)
                los_prob_matrix[i, j] = p_los

                pl_db = self._path_loss_model.compute(distance_3d, elevation_deg)
                gain_linear = 10.0 ** (-pl_db / 10.0) * (fading_amplitudes[i, j] ** 2)
                channel_gains[i, j] = gain_linear

                tx_power_w = 10.0 ** ((self.max_tx_power_dbm - 30.0) / 10.0)
                noise_psd_w_hz = 10.0 ** ((self.noise_power_dbm - 30.0) / 10.0)
                noise_w = noise_psd_w_hz * self.bandwidth
                snr_linear = (tx_power_w * gain_linear) / (noise_w + 1e-30)
                snr_db_matrix[i, j] = float(10.0 * np.log10(snr_linear + 1e-30))
                data_rates[i, j] = self.compute_data_rate(gain_linear, self.max_tx_power_dbm)

        return ChannelState(
            channel_gains=channel_gains,
            snr_db=snr_db_matrix,
            data_rates_mbps=data_rates,
            los_prob=los_prob_matrix,
            time_slot=time_slot,
        )

    @property
    def state(self) -> Optional[ChannelState]:
        """Return the last computed channel state."""
        return self._current_state
