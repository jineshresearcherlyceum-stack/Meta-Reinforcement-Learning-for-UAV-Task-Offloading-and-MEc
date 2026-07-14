"""
utils/visualization.py
======================
Visualisation and Plotting Utilities.

Provides functions to plot and render environment states, training graphs,
and comparison charts:
  - Learning curves (Reward vs. Training Steps).
  - CPU budget split charts (Perception vs. Offloading CPU partitions).
  - 3-D trajectory rendering of UAV flights.
  - Ablation comparison bar charts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def plot_learning_curve(
    rewards_history: List[float],
    save_path: Path,
    window: int = 50,
    title: str = "Meta-RL Training Reward Curve",
) -> None:
    """Plot training reward curve with rolling mean."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not rewards_history:
        logger.warning("Empty rewards history; skipping learning curve plot.")
        return

    rewards = np.asarray(rewards_history, dtype=np.float64)
    steps = np.arange(1, len(rewards) + 1)

    if len(rewards) >= window:
        kernel = np.ones(window) / window
        rolling = np.convolve(rewards, kernel, mode="valid")
        roll_steps = steps[window - 1:]
    else:
        rolling = rewards
        roll_steps = steps

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, rewards, alpha=0.3, color="steelblue", label="Raw reward")
    ax.plot(roll_steps, rolling, color="darkblue", linewidth=2, label=f"Rolling mean (w={window})")
    ax.set_xlabel("Meta-iteration")
    ax.set_ylabel("Average reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Learning curve saved to %s", save_path)


def plot_uav_trajectories_3d(
    uav_paths: np.ndarray,
    user_positions: np.ndarray,
    save_path: Path,
    area_size: Optional[tuple] = None,
) -> None:
    """Plot 3-D flight trajectory paths of cooperative UAVs."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    uav_paths = np.asarray(uav_paths, dtype=np.float32)
    user_positions = np.asarray(user_positions, dtype=np.float32)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    n_uavs = uav_paths.shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, n_uavs))

    for u in range(n_uavs):
        ax.plot(
            uav_paths[:, u, 0],
            uav_paths[:, u, 1],
            uav_paths[:, u, 2],
            color=colors[u],
            linewidth=1.5,
            label=f"UAV {u}",
        )
        ax.scatter(
            uav_paths[-1, u, 0],
            uav_paths[-1, u, 1],
            uav_paths[-1, u, 2],
            color=colors[u],
            marker="^",
            s=80,
        )

    if user_positions.ndim == 2:
        ux = user_positions[:, 0]
        uy = user_positions[:, 1]
        uz = user_positions[:, 2] if user_positions.shape[1] > 2 else np.zeros(len(ux))
        ax.scatter(ux, uy, uz, c="red", marker="o", s=30, alpha=0.6, label="Users")

    if area_size is not None:
        ax.set_xlim(0, area_size[0])
        ax.set_ylim(0, area_size[1])

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("UAV Trajectories")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("3-D trajectory plot saved to %s", save_path)


def plot_cpu_budget_split(
    perception_cpu: List[float],
    task_cpu: List[float],
    total_cpu: float,
    save_path: Path,
) -> None:
    """Plot MEC server CPU resource partitioning history as stacked area chart."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not perception_cpu:
        logger.warning("Empty CPU history; skipping CPU budget plot.")
        return

    steps = np.arange(len(perception_cpu))
    perception = np.asarray(perception_cpu, dtype=np.float64)
    task = np.asarray(task_cpu, dtype=np.float64)
    idle = np.clip(total_cpu - perception - task, 0.0, total_cpu)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(
        steps,
        perception,
        task,
        idle,
        labels=["Perception CPU", "Task CPU", "Idle CPU"],
        colors=["#e74c3c", "#3498db", "#ecf0f1"],
        alpha=0.85,
    )
    ax.axhline(total_cpu, color="black", linestyle="--", linewidth=1, label=f"Total ({total_cpu} GHz)")
    ax.set_xlabel("Time slot")
    ax.set_ylabel("CPU (GHz)")
    ax.set_title("Perception-Aware CPU Budget Coupling")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("CPU budget plot saved to %s", save_path)


def plot_ablation_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: Path,
    metric_key: str = "mean_reward",
) -> None:
    """Bar chart comparing ablation study variants."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    names = list(results.keys())
    values = [results[n].get(metric_key, 0.0) for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=plt.cm.Set2(np.linspace(0, 1, len(names))))
    ax.set_ylabel(metric_key.replace("_", " ").title())
    ax.set_title("Ablation Study Comparison")
    ax.tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Ablation comparison plot saved to %s", save_path)
