"""
environment/multi_uav_env.py
=============================
Core Gymnasium environment: Multi-UAV Cooperative MEC Offloading.

Overview
--------
This module implements ``MultiUAVMECEnv``, a fully compliant
``gymnasium.Env`` that models the joint problem of:
  - Multi-UAV 3-D trajectory planning.
  - Task offloading decision (local / MEC / drop).
  - MEC CPU resource allocation with perception budget coupling.
  - Dynamic wireless channel conditions (air-to-ground).

The environment follows the episodic MDP formulation described in the
PhD paper:
  - **State** s_t : UAV positions, battery levels, task queues, channel
    gain estimates, MEC CPU budget, and perception load (Section III-A).
  - **Action** a_t : UAV velocity vector + offloading decisions + CPU fraction
    (mixed continuous/discrete; wrapped as a single Box for PPO).
  - **Reward** r_t : Defined in ``reward_function.py`` (latency, energy,
    fairness, perception accuracy trade-off).

Component Dependencies
----------------------
- ``channel_model.py``   → wireless channel gain at each step.
- ``task_generator.py``  → arrival of new computation tasks.
- ``cpu_scheduler.py``   → per-task CPU allocation decisions.
- ``energy_model.py``    → UAV propulsion + communication energy.
- ``mobility_model.py``  → UAV 3-D position updates.
- ``reward_function.py`` → scalar reward computation.
- ``state_builder.py``   → flat observation vector construction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from environment.channel_model import ChannelModel
from environment.cpu_scheduler import CPUScheduler
from environment.energy_model import EnergyModel
from environment.mobility_model import MobilityModel
from environment.reward_function import RewardFunction, RewardWeights
from environment.state_builder import StateBuilder, StateBuilderConfig
from environment.task_generator import TaskGenerator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Type Aliases
# ---------------------------------------------------------------------------

Observation = np.ndarray       # Flat float32 observation vector
Action      = np.ndarray       # Flat float32 action vector
Info        = Dict[str, Any]   # Step info dict


# ---------------------------------------------------------------------------
# Environment Configuration
# ---------------------------------------------------------------------------


@dataclass
class EnvConfig:
    """Snapshot of all environment hyper-parameters used at construction time.

    Populated from ``configs/environment.yaml`` by the training script.
    """

    num_uavs: int = 4
    num_ground_users: int = 20
    num_mec_servers: int = 3
    area_size: Tuple[float, float] = (1000.0, 1000.0)
    altitude_range: Tuple[float, float] = (50.0, 150.0)
    max_episode_steps: int = 500
    time_slot_duration: float = 1.0
    total_mec_cpu_ghz: float = 20.0
    perception_cpu_reserve_ghz: float = 2.0
    # Channel parameters
    carrier_frequency: float = 2.0e9
    bandwidth: float = 10.0e6
    noise_power_dbm: float = -174.0
    max_tx_power_dbm: float = 30.0
    nakagami_m: float = 2.0
    environment: str = "urban"
    # Energy parameters
    battery_capacity_wh: float = 500.0
    hover_power_w: float = 100.0
    tx_power_w: float = 0.5
    uav_max_speed: float = 20.0
    # Task parameters
    arrival_rate: float = 0.5
    cpu_cycles_range: Tuple[float, float] = (1.0e8, 1.0e10)
    data_size_range: Tuple[float, float] = (0.1, 5.0)
    deadline_range: Tuple[int, int] = (2, 20)
    max_queue_length: int = 50
    # Scheduler
    max_cpu_per_task_ghz: float = 5.0
    # Reward weights
    reward_latency_w: float = 1.0
    reward_energy_w: float = 0.5
    reward_fairness_w: float = 0.3
    reward_detection_w: float = 0.7
    reward_overflow_w: float = 2.0
    # Misc
    seed: int = 42
    normalize_obs: bool = True
    static_uavs: bool = False
    fixed_perception_load_ghz: Optional[float] = None


def env_config_from_dict(cfg: Dict[str, Any]) -> EnvConfig:
    """Build an EnvConfig from a nested config dictionary (environment.yaml)."""
    sc  = cfg.get("scenario", {})
    ch  = cfg.get("channel_model", {})
    tg  = cfg.get("task_generator", {})
    cs  = cfg.get("cpu_scheduler", {})
    em  = cfg.get("energy_model", {})
    mob = cfg.get("mobility_model", {})
    rew = cfg.get("reward", {})
    rw  = rew.get("weights", {})
    st  = cfg.get("state_space", {})
    pr  = cfg.get("perception", {})
    proj = cfg.get("project", {})

    cpu_range_raw = tg.get("cpu_cycles_range", [1.0e8, 1.0e10])
    data_range_raw = tg.get("data_size_range", [0.1, 5.0])
    dl_range_raw = tg.get("deadline_range", [2, 20])
    area_raw = sc.get("area_size", [1000, 1000])
    alt_raw = sc.get("altitude_range", [50, 150])

    return EnvConfig(
        num_uavs=sc.get("num_uavs", 4),
        num_ground_users=sc.get("num_ground_users", 20),
        num_mec_servers=sc.get("num_mec_servers", 3),
        area_size=(float(area_raw[0]), float(area_raw[1])),
        altitude_range=(float(alt_raw[0]), float(alt_raw[1])),
        max_episode_steps=sc.get("max_episode_steps", 500),
        time_slot_duration=sc.get("time_slot_duration", 1.0),
        total_mec_cpu_ghz=cs.get("total_mec_cpu_ghz", 20.0),
        perception_cpu_reserve_ghz=pr.get("perception_cpu_reserve_ghz", 2.0),
        carrier_frequency=float(ch.get("carrier_frequency", 2.0e9)),
        bandwidth=float(ch.get("bandwidth", 10.0e6)),
        noise_power_dbm=float(ch.get("noise_power_dbm", -174.0)),
        max_tx_power_dbm=float(ch.get("max_transmission_power_dbm", 30.0)),
        nakagami_m=float(ch.get("nakagami_m", 2.0)),
        environment=ch.get("los_probability_model", "urban").replace("ITU-R", "urban").lower(),
        battery_capacity_wh=em.get("uav_battery_capacity_wh", 500.0),
        hover_power_w=em.get("uav_propulsion_power_hover", 100.0),
        tx_power_w=em.get("communication_power_tx_w", 0.5),
        uav_max_speed=mob.get("max_speed", 20.0),
        arrival_rate=tg.get("arrival_rate", 0.5),
        cpu_cycles_range=(float(cpu_range_raw[0]), float(cpu_range_raw[1])),
        data_size_range=(float(data_range_raw[0]), float(data_range_raw[1])),
        deadline_range=(int(dl_range_raw[0]), int(dl_range_raw[1])),
        max_queue_length=tg.get("max_queue_length", 50),
        max_cpu_per_task_ghz=cs.get("max_cpu_per_task_ghz", 5.0),
        reward_latency_w=rw.get("latency", 1.0),
        reward_energy_w=rw.get("energy", 0.5),
        reward_fairness_w=rw.get("fairness", 0.3),
        reward_detection_w=rw.get("detection_accuracy", 0.7),
        reward_overflow_w=rw.get("queue_overflow", 2.0),
        seed=proj.get("seed", 42),
        normalize_obs=st.get("normalize", True),
        static_uavs=sc.get("static_uavs", False),
        fixed_perception_load_ghz=pr.get("fixed_perception_load_ghz"),
    )


# ---------------------------------------------------------------------------
# Main Environment
# ---------------------------------------------------------------------------


class MultiUAVMECEnv(gym.Env):
    """Multi-UAV MEC offloading environment with perception-aware CPU coupling.

    Conforms to the ``gymnasium.Env`` interface (v0.26+).

    Parameters
    ----------
    config : EnvConfig
        Simulation configuration object.
    render_mode : Optional[str]
        ``"human"`` for Matplotlib window, ``"rgb_array"`` for array output,
        or ``None`` to disable rendering.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        config: EnvConfig,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self._rng = np.random.default_rng(config.seed)
        self._step_count: int = 0

        # Instantiate sub-models
        self._channel_model = ChannelModel(
            num_uavs=config.num_uavs,
            num_nodes=config.num_ground_users,
            bandwidth=config.bandwidth,
            noise_power_dbm=config.noise_power_dbm,
            carrier_frequency=config.carrier_frequency,
            environment=config.environment,
            nakagami_m=config.nakagami_m,
            max_tx_power_dbm=config.max_tx_power_dbm,
            rng=np.random.default_rng(config.seed + 1),
        )
        self._task_generator = TaskGenerator(
            num_users=config.num_ground_users,
            arrival_rate=config.arrival_rate,
            cpu_cycles_range=config.cpu_cycles_range,
            data_size_range=config.data_size_range,
            deadline_range=config.deadline_range,
            max_queue_length=config.max_queue_length,
            rng=np.random.default_rng(config.seed + 2),
        )
        self._cpu_scheduler = CPUScheduler(
            total_mec_cpu_ghz=config.total_mec_cpu_ghz,
            perception_cpu_reserve_ghz=config.perception_cpu_reserve_ghz,
            max_cpu_per_task_ghz=config.max_cpu_per_task_ghz,
        )
        self._energy_model = EnergyModel(
            num_uavs=config.num_uavs,
            battery_capacity_wh=config.battery_capacity_wh,
            slot_duration_s=config.time_slot_duration,
            hover_power_w=config.hover_power_w,
            tx_power_w=config.tx_power_w,
        )
        self._mobility_model = MobilityModel(
            num_nodes=config.num_uavs,
            area_size=config.area_size,
            altitude_range=config.altitude_range,
            max_speed=config.uav_max_speed,
            rng=np.random.default_rng(config.seed + 3),
        )
        self._user_mobility = MobilityModel(
            num_nodes=config.num_ground_users,
            area_size=config.area_size,
            altitude_range=None,  # Ground users stay at z=0
            max_speed=2.0,        # Pedestrian speed
            rng=np.random.default_rng(config.seed + 4),
        )
        self._reward_function = RewardFunction(
            weights=RewardWeights(
                latency=config.reward_latency_w,
                energy=config.reward_energy_w,
                fairness=config.reward_fairness_w,
                detection_accuracy=config.reward_detection_w,
                queue_overflow=config.reward_overflow_w,
            ),
        )
        state_cfg = StateBuilderConfig(
            normalize=config.normalize_obs,
            area_size=config.area_size,
            altitude_range=config.altitude_range,
            max_speed=config.uav_max_speed,
            max_queue_length=config.max_queue_length,
            total_mec_cpu_ghz=config.total_mec_cpu_ghz,
        )
        self._state_builder = StateBuilder(
            config=state_cfg,
            num_uavs=config.num_uavs,
            num_users=config.num_ground_users,
        )

        # Runtime state placeholders
        self._uav_positions: np.ndarray = np.zeros((config.num_uavs, 3))
        self._user_positions: np.ndarray = np.zeros((config.num_ground_users, 3))
        self._current_perception_load: float = config.perception_cpu_reserve_ghz

        # Define observation & action spaces
        obs_dim = self._compute_obs_dim()
        act_dim = self._compute_act_dim()

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(act_dim,),
            dtype=np.float32,
        )
        logger.info(
            "MultiUAVMECEnv | obs_dim=%d act_dim=%d num_uavs=%d num_users=%d",
            obs_dim,
            act_dim,
            config.num_uavs,
            config.num_ground_users,
        )

    # ------------------------------------------------------------------
    # Gymnasium Interface
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Observation, Info]:
        """Reset the environment to an initial state.

        Returns
        -------
        observation : np.ndarray
            Initial flattened observation vector.
        info : dict
            Auxiliary reset information.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._step_count = 0

        # Reset all sub-models
        self._uav_positions = self._mobility_model.reset()
        self._user_positions = self._user_mobility.reset()

        # Ensure ground users stay on ground (z=0)
        self._user_positions[:, 2] = 0.0

        self._energy_model.reset()
        self._task_generator.reset()
        self._cpu_scheduler.reset()

        # Initialise channel state
        channel_state = self._channel_model.reset(
            self._uav_positions, self._user_positions
        )

        # Reset perception load to minimum reserve
        self._current_perception_load = self.config.perception_cpu_reserve_ghz

        # Build initial observation
        obs = self._build_obs(channel_state)
        info: Info = {"step": 0, "task_stats": self._task_generator.stats}
        return obs, info

    def step(self, action: Action) -> Tuple[Observation, float, bool, bool, Info]:
        """Execute one time-slot transition given the agent's action.

        Parameters
        ----------
        action : np.ndarray
            Flattened action vector from the PPO policy (in [-1, 1]).

        Returns
        -------
        observation : np.ndarray
        reward : float
        terminated : bool
        truncated : bool
        info : dict
        """
        self._step_count += 1

        # Decode action
        decoded = self._apply_action(action)
        velocity_commands = decoded["velocity_commands"]   # (num_uavs, 3)
        offload_decisions = decoded["offload_decisions"]   # (num_users,)
        cpu_fractions     = decoded["cpu_fractions"]       # (num_users,)

        # Update UAV positions (skip if static_uavs ablation flag is set)
        if not self.config.static_uavs:
            self._uav_positions = self._mobility_model.update(
                velocity_commands, dt=self.config.time_slot_duration
            )
        # Ground users do slow random walk
        self._user_positions = self._user_mobility.update(
            self._rng.normal(0, 0.5, (self.config.num_ground_users, 3)).astype(np.float32),
            dt=self.config.time_slot_duration,
        )
        self._user_positions[:, 2] = 0.0

        # Update channel model
        channel_state = self._channel_model.update(
            self._uav_positions, self._user_positions, self._step_count
        )

        # Task arrivals + ageing
        queue_snapshot = self._task_generator.step(self._step_count)

        # Collect head-of-line tasks; admit only if offload decision >= 0.5
        hol_tasks = self._task_generator.get_head_of_line_tasks()
        admitted_tasks: List = []
        admitted_cpu_fractions: List[float] = []
        for user_id, task in enumerate(hol_tasks):
            if task is None:
                continue
            if offload_decisions[user_id] >= 0.5:
                admitted_tasks.append(task)
                admitted_cpu_fractions.append(float(cpu_fractions[user_id]))

        # Perception load: fixed (ablation) or stochastic model
        if self.config.fixed_perception_load_ghz is not None:
            self._current_perception_load = float(self.config.fixed_perception_load_ghz)
        else:
            avg_data_rate = float(np.mean(channel_state.data_rates_mbps))
            self._current_perception_load = self._simulate_perception_load(avg_data_rate)

        # CPU scheduling
        cpu_frac_array = np.array(admitted_cpu_fractions, dtype=np.float32) if admitted_cpu_fractions else np.array([])
        cpu_alloc, sched_metrics = self._cpu_scheduler.allocate(
            tasks=admitted_tasks,
            cpu_fractions=cpu_frac_array,
            perception_load_ghz=self._current_perception_load,
        )

        # Compute latencies for admitted tasks
        latencies = np.zeros(len(admitted_tasks), dtype=np.float32)
        for idx, task in enumerate(admitted_tasks):
            alloc_ghz = cpu_alloc.task_allocations.get(task.task_id, 0.0)
            if alloc_ghz > 0.0:
                # Transmission latency + computation latency
                data_rate_mbps = float(np.max(channel_state.data_rates_mbps[:, task.user_id]))
                tx_latency = (task.data_size_mb * 8.0) / (data_rate_mbps + 1e-6)  # seconds
                comp_latency = self._cpu_scheduler.estimate_completion_time(task, alloc_ghz)
                latencies[idx] = tx_latency + comp_latency
                # Mark task as completed and dequeue
                self._task_generator.dequeue(task.user_id, task.task_id)

        # Energy update — UAVs relay for users assigned to nearest UAV
        speed_magnitudes = np.linalg.norm(
            self._mobility_model.velocities, axis=1
        )
        tx_active = np.zeros(self.config.num_uavs, dtype=bool)
        for task in admitted_tasks:
            user_pos = self._user_positions[task.user_id]
            distances = np.linalg.norm(self._uav_positions - user_pos, axis=1)
            nearest_uav = int(np.argmin(distances))
            tx_active[nearest_uav] = True
        energy_breakdowns = self._energy_model.step(speed_magnitudes, tx_active)
        energies = np.array([e.total_j for e in energy_breakdowns], dtype=np.float32)

        # Simulate detection confidence based on channel quality
        detection_confidence = float(np.clip(
            np.mean(channel_state.los_prob) * 0.8 + 0.2, 0.0, 1.0
        ))

        # Compute reward
        reward, reward_components = self._reward_function.compute(
            latencies=latencies,
            energies=energies,
            queue_overflows=queue_snapshot.overflow_count,
            expired_tasks=queue_snapshot.expired_count,
            detection_confidence=detection_confidence,
        )

        # Build next observation
        obs = self._build_obs(channel_state)

        # Terminal conditions
        terminated = self._energy_model.any_depleted()
        truncated  = self._step_count >= self.config.max_episode_steps

        info: Info = {
            "step": self._step_count,
            "reward_components": reward_components,
            "sched_metrics": {
                "cpu_util": sched_metrics.cpu_utilisation_ratio,
                "perception_ratio": sched_metrics.perception_ratio,
                "num_allocated": sched_metrics.num_allocated_tasks,
                "num_starved": sched_metrics.num_starved_tasks,
                "avg_comp_time": sched_metrics.avg_completion_time_s,
            },
            "task_stats": self._task_generator.stats,
            "battery_ratios": self._energy_model.battery_ratios.tolist(),
            "queue_overflow": queue_snapshot.overflow_count,
            "queue_expired": queue_snapshot.expired_count,
            "detection_confidence": detection_confidence,
        }

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """Render the current environment state using Matplotlib 3-D plot."""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        except ImportError:
            logger.warning("matplotlib not available. Cannot render.")
            return None

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

        # Plot UAV positions
        uav_x = self._uav_positions[:, 0]
        uav_y = self._uav_positions[:, 1]
        uav_z = self._uav_positions[:, 2]
        ax.scatter(uav_x, uav_y, uav_z, c="blue", marker="^", s=100, label="UAVs")

        # Plot ground users
        usr_x = self._user_positions[:, 0]
        usr_y = self._user_positions[:, 1]
        ax.scatter(usr_x, usr_y, np.zeros(len(usr_x)), c="red", marker="o", s=40, label="Users")

        ax.set_xlim(0, self.config.area_size[0])
        ax.set_ylim(0, self.config.area_size[1])
        ax.set_zlim(0, self.config.altitude_range[1] + 10)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title(f"MultiUAV-MEC Environment — Step {self._step_count}")
        ax.legend()

        if self.render_mode == "rgb_array":
            fig.canvas.draw()
            w, h = fig.canvas.get_width_height()
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(h, w, 3)
            plt.close(fig)
            return buf
        else:
            plt.show(block=False)
            plt.pause(0.05)
            plt.close(fig)
            return None

    def close(self) -> None:
        """Clean up rendering resources."""
        logger.debug("MultiUAVMECEnv.close() called.")

    # ------------------------------------------------------------------
    # Private Helpers
    # ------------------------------------------------------------------

    def _build_obs(self, channel_state) -> Observation:
        """Construct the observation vector from all sub-model states."""
        return self._state_builder.build_state(
            uav_positions=self._uav_positions.astype(np.float32),
            uav_velocities=self._mobility_model.velocities.astype(np.float32),
            uav_batteries=self._energy_model.battery_ratios.astype(np.float32),
            channel_gains=channel_state.channel_gains.astype(np.float32),
            queue_lengths=self._task_generator.get_queue_lengths(),
            remaining_cpu=float(self._cpu_scheduler.available_task_budget(
                self._current_perception_load
            )),
            perception_cpu_load=self._current_perception_load,
        )

    def _apply_action(self, action: Action) -> Dict[str, Any]:
        """Decode and apply the flat action vector to sub-models.

        Action layout (all in [-1, 1]):
          [0 : 3*N_uavs]           → UAV velocity commands (vx, vy, vz) for each UAV
          [3*N_uavs : 3*N_uavs+N_users] → offload decision per user (≥ 0 → offload)
          [3*N_uavs+N_users : ...]      → CPU fraction per user task

        Parameters
        ----------
        action : np.ndarray
            Flat action vector of shape ``(act_dim,)``.

        Returns
        -------
        Dict[str, Any]
            Decoded action components.
        """
        n = self.config.num_uavs
        u = self.config.num_ground_users

        # UAV velocity commands: scale from [-1,1] to [-max_speed, max_speed]
        vel_raw = action[:3 * n].reshape(n, 3)
        velocity_commands = vel_raw * self.config.uav_max_speed

        # Offload decisions: [-1,1] → [0,1] (≥ 0.5 means offload)
        offload_start = 3 * n
        offload_raw = action[offload_start : offload_start + u]
        offload_decisions = (offload_raw + 1.0) / 2.0

        # CPU fractions: [-1,1] → [0,1]
        cpu_start = offload_start + u
        cpu_raw = action[cpu_start : cpu_start + u]
        cpu_fractions = (cpu_raw + 1.0) / 2.0

        return {
            "velocity_commands": velocity_commands.astype(np.float32),
            "offload_decisions": offload_decisions.astype(np.float32),
            "cpu_fractions": cpu_fractions.astype(np.float32),
        }

    def _simulate_perception_load(self, avg_data_rate_mbps: float) -> float:
        """Simulate perception pipeline CPU load using a stochastic model.

        During training, perception CPU is estimated via a Gaussian model
        conditioned on channel quality. Real YOLOv8 inference is used at eval.

        Parameters
        ----------
        avg_data_rate_mbps : float
            Average UAV-to-user data rate.

        Returns
        -------
        float
            Estimated perception pipeline CPU load in GHz.
        """
        # Base load is the minimum reserve; channel quality increases demand
        quality = float(np.clip(avg_data_rate_mbps / 50.0, 0.0, 1.0))
        mean_load = self.config.perception_cpu_reserve_ghz * (1.0 + quality)
        noise = float(self._rng.normal(0.0, 0.2))
        load = float(np.clip(mean_load + noise, self.config.perception_cpu_reserve_ghz, 5.0))
        return load

    def _compute_obs_dim(self) -> int:
        """Compute the total observation vector dimension."""
        n = self.config.num_uavs
        u = self.config.num_ground_users
        # Position (3) + velocity (3) + battery (1) = 7 per UAV
        # Channel gains (N_uavs × N_users) flattened
        # Queue lengths (N_users)
        # remaining_cpu (1) + perception_load (1)
        return 7 * n + n * u + u + 2

    def _compute_act_dim(self) -> int:
        """Compute the total action vector dimension."""
        n = self.config.num_uavs
        u = self.config.num_ground_users
        # UAV velocities (3 per UAV) + offload decisions + cpu fractions
        return 3 * n + 2 * u
