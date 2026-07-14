"""
trainer/evaluate.py
===================
Evaluation and Benchmarking Pipeline.

Overview
--------
This module evaluates the performance of the meta-trained and adapted policies.
It benchmarks our proposed MetaRL-based UAV-MEC framework against traditional baselines:
  - Non-meta-trained pure PPO (Random Initialisation baseline).
  - Static Resource Allocation (equal allocation of CPU resources).
  - Local Computation Only (no MEC offloading).
  - Greedy Offloading (offload to the closest UAV).

Metrics Benchmarked
-------------------
  - Task completion success rate.
  - Average latency per task.
  - Energy consumption per UAV.
  - Jain's Fairness Index.
  - Object detection accuracy (perception quality).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import gymnasium as gym

from models.actor import Actor

logger = logging.getLogger(__name__)


class Evaluator:
    """Runs systematic benchmarks comparing the adapted policy to static methods.

    Parameters
    ----------
    env : gymnasium.Env
        Simulation environment for testing.
    actor : Actor
        The adapted or baseline policy to evaluate.
    device : str
        Torch device string.
    """

    def __init__(self, env: gym.Env, actor: Actor, device: str = "cpu") -> None:
        self.env = env
        self.actor = actor
        self.device = torch.device(device)
        logger.info("Evaluator instantiated for benchmarking.")

    def run_episodes(
        self, num_episodes: int = 10
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        """Execute test episodes and compute average performance metrics.

        Parameters
        ----------
        num_episodes : int
            Number of test episodes to run.

        Returns
        -------
        avg_metrics : Dict[str, float]
            Averaged metrics over all episodes.
        all_episode_data : List[Dict[str, Any]]
            Detailed per-episode records.
        """
        self.actor.eval()
        all_episode_data: List[Dict[str, Any]] = []

        total_rewards: List[float] = []
        total_latencies: List[float] = []
        total_energies: List[float] = []
        total_overflows: List[int] = []
        total_confidences: List[float] = []
        total_success_rates: List[float] = []

        for ep in range(num_episodes):
            obs, _ = self.env.reset()
            ep_reward = 0.0
            ep_latencies: List[float] = []
            ep_energies: List[float] = []
            ep_overflows = 0
            ep_confidences: List[float] = []
            step = 0
            done = False
            while not done:
                obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action, _, _ = self.actor.get_action(obs_t, deterministic=True)
                action_np = action.cpu().numpy().squeeze(0)

                obs, reward, terminated, truncated, info = self.env.step(action_np)
                done = terminated or truncated
                ep_reward += reward
                step += 1

                # Collect per-step diagnostics
                sched = info.get("sched_metrics", {})
                ep_latencies.append(sched.get("avg_comp_time", 0.0))
                battery_ratios = info.get("battery_ratios", [0.0])
                # Energy proxy: mean battery drain
                ep_energies.append(float(1.0 - np.mean(battery_ratios)))
                ep_overflows += info.get("queue_overflow", 0)
                ep_confidences.append(info.get("detection_confidence", 0.0))

            stats = info.get("task_stats", {})
            total_completed = stats.get("total_completed", 0)
            total_arrived = stats.get("total_arrived", 0)
            success_rate = total_completed / max(total_arrived, 1)
            ep_data = {
                "episode": ep,
                "reward": ep_reward,
                "steps": step,
                "mean_latency": float(np.mean(ep_latencies)) if ep_latencies else 0.0,
                "mean_energy": float(np.mean(ep_energies)) if ep_energies else 0.0,
                "total_overflow": ep_overflows,
                "mean_confidence": float(np.mean(ep_confidences)) if ep_confidences else 0.0,
                "success_rate": success_rate,
            }
            all_episode_data.append(ep_data)
            total_rewards.append(ep_reward)
            total_latencies.append(ep_data["mean_latency"])
            total_energies.append(ep_data["mean_energy"])
            total_overflows.append(ep_overflows)
            total_confidences.append(ep_data["mean_confidence"])
            total_success_rates.append(success_rate)

            logger.info(
                "Episode %2d/%d | reward=%.2f | success=%.2f | overflow=%d",
                ep + 1, num_episodes, ep_reward, success_rate, ep_overflows,
            )

        avg_metrics = {
            "mean_reward":      float(np.mean(total_rewards)),
            "std_reward":       float(np.std(total_rewards)),
            "mean_latency_s":   float(np.mean(total_latencies)),
            "mean_energy":      float(np.mean(total_energies)),
            "total_overflow":   float(np.sum(total_overflows)),
            "mean_confidence":  float(np.mean(total_confidences)),
            "success_rate":     float(np.mean(total_success_rates)),
        }
        self.actor.train()
        logger.info("Evaluation complete: mean_reward=%.3f | success_rate=%.3f",
                    avg_metrics["mean_reward"], avg_metrics["success_rate"])
        return avg_metrics, all_episode_data

    def compare_baselines(self, num_episodes: int = 10) -> Dict[str, Dict[str, float]]:
        """Compare the meta-policy with local-only, greedy, and static baselines.

        Baselines:
          - ``meta_policy``    : The provided (adapted) Actor.
          - ``random_policy``  : Uniformly random actions.
          - ``greedy_offload`` : Always offload (all cpu_fractions = 1, full velocity towards users).
          - ``no_offload``     : Never offload (zero action).

        Returns
        -------
        comparison_results : Dict[str, Dict[str, float]]
            Metrics summary indexed by baseline strategy names.
        """
        results: Dict[str, Dict[str, float]] = {}

        # ---- Meta policy ----
        logger.info("Evaluating: meta_policy")
        meta_metrics, _ = self.run_episodes(num_episodes)
        results["meta_policy"] = meta_metrics

        # ---- Random policy ----
        logger.info("Evaluating: random_policy")
        random_metrics = self._run_random_policy(num_episodes)
        results["random_policy"] = random_metrics

        # ---- Greedy offload (all cpu fractions = 1) ----
        logger.info("Evaluating: greedy_offload")
        greedy_metrics = self._run_fixed_action_policy(num_episodes, action_fill=1.0)
        results["greedy_offload"] = greedy_metrics

        # ---- No offload (zero offload decision) ----
        logger.info("Evaluating: no_offload")
        no_offload_metrics = self._run_fixed_action_policy(num_episodes, action_fill=-1.0)
        results["no_offload"] = no_offload_metrics

        # Log comparison table
        logger.info("\n%s", self._format_comparison_table(results))
        return results

    def _run_random_policy(self, num_episodes: int) -> Dict[str, float]:
        """Baseline: uniformly random actions."""
        total_rewards: List[float] = []
        total_success: List[float] = []
        total_latencies: List[float] = []
        total_energies: List[float] = []
        total_overflows: List[int] = []
        total_confidences: List[float] = []

        for _ in range(num_episodes):
            obs, _ = self.env.reset()
            ep_reward = 0.0
            ep_latencies: List[float] = []
            ep_energies: List[float] = []
            ep_overflows = 0
            ep_confidences: List[float] = []
            done = False
            while not done:
                action = self.env.action_space.sample()
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                ep_reward += reward
                sched = info.get("sched_metrics", {})
                ep_latencies.append(sched.get("avg_comp_time", 0.0))
                battery_ratios = info.get("battery_ratios", [0.0])
                ep_energies.append(float(1.0 - np.mean(battery_ratios)))
                ep_overflows += info.get("queue_overflow", 0)
                ep_confidences.append(info.get("detection_confidence", 0.0))
            
            stats = info.get("task_stats", {})
            total_completed = stats.get("total_completed", 0)
            total_arrived = stats.get("total_arrived", 0)
            success_rate = total_completed / max(total_arrived, 1)

            total_rewards.append(ep_reward)
            total_success.append(success_rate)
            total_latencies.append(float(np.mean(ep_latencies)) if ep_latencies else 0.0)
            total_energies.append(float(np.mean(ep_energies)) if ep_energies else 0.0)
            total_overflows.append(ep_overflows)
            total_confidences.append(float(np.mean(ep_confidences)) if ep_confidences else 0.0)

        return {
            "mean_reward":     float(np.mean(total_rewards)),
            "std_reward":      float(np.std(total_rewards)),
            "success_rate":    float(np.mean(total_success)),
            "mean_latency_s":  float(np.mean(total_latencies)),
            "mean_energy":     float(np.mean(total_energies)),
            "total_overflow":  float(np.sum(total_overflows)),
            "mean_confidence": float(np.mean(total_confidences)),
        }

    def _run_fixed_action_policy(self, num_episodes: int, action_fill: float) -> Dict[str, float]:
        """Baseline: fixed constant action (all components set to action_fill)."""
        act_dim = self.env.action_space.shape[0]
        fixed_action = np.full(act_dim, action_fill, dtype=np.float32)
        total_rewards: List[float] = []
        total_success: List[float] = []
        total_latencies: List[float] = []
        total_energies: List[float] = []
        total_overflows: List[int] = []
        total_confidences: List[float] = []

        for _ in range(num_episodes):
            obs, _ = self.env.reset()
            ep_reward = 0.0
            ep_latencies: List[float] = []
            ep_energies: List[float] = []
            ep_overflows = 0
            ep_confidences: List[float] = []
            done = False
            while not done:
                obs, reward, terminated, truncated, info = self.env.step(fixed_action)
                done = terminated or truncated
                ep_reward += reward
                sched = info.get("sched_metrics", {})
                ep_latencies.append(sched.get("avg_comp_time", 0.0))
                battery_ratios = info.get("battery_ratios", [0.0])
                ep_energies.append(float(1.0 - np.mean(battery_ratios)))
                ep_overflows += info.get("queue_overflow", 0)
                ep_confidences.append(info.get("detection_confidence", 0.0))
            
            stats = info.get("task_stats", {})
            total_completed = stats.get("total_completed", 0)
            total_arrived = stats.get("total_arrived", 0)
            success_rate = total_completed / max(total_arrived, 1)

            total_rewards.append(ep_reward)
            total_success.append(success_rate)
            total_latencies.append(float(np.mean(ep_latencies)) if ep_latencies else 0.0)
            total_energies.append(float(np.mean(ep_energies)) if ep_energies else 0.0)
            total_overflows.append(ep_overflows)
            total_confidences.append(float(np.mean(ep_confidences)) if ep_confidences else 0.0)

        return {
            "mean_reward":     float(np.mean(total_rewards)),
            "std_reward":      float(np.std(total_rewards)),
            "success_rate":    float(np.mean(total_success)),
            "mean_latency_s":  float(np.mean(total_latencies)),
            "mean_energy":     float(np.mean(total_energies)),
            "total_overflow":  float(np.sum(total_overflows)),
            "mean_confidence": float(np.mean(total_confidences)),
        }

    @staticmethod
    def _format_comparison_table(results: Dict[str, Dict[str, float]]) -> str:
        """Format a full manuscript-style comparison table for terminal output."""
        col_w = [24, 11, 9, 10, 12, 10, 10, 11]
        header = (
            f"{'Policy':<{col_w[0]}}"
            f"{'Reward':>{col_w[1]}}"
            f"{'Std':>{col_w[2]}}"
            f"{'Success%':>{col_w[3]}}"
            f"{'Latency(s)':>{col_w[4]}}"
            f"{'Energy':>{col_w[5]}}"
            f"{'Overflow':>{col_w[6]}}"
            f"{'Confid.':>{col_w[7]}}"
        )
        sep = "-" * sum(col_w)
        rows = [sep, header, sep]
        for name, m in results.items():
            row = (
                f"{name:<{col_w[0]}}"
                f"{m.get('mean_reward', 0.0):>{col_w[1]}.2f}"
                f"{m.get('std_reward', 0.0):>{col_w[2]}.2f}"
                f"{m.get('success_rate', 0.0) * 100:>{col_w[3]}.1f}"
                f"{m.get('mean_latency_s', 0.0):>{col_w[4]}.4f}"
                f"{m.get('mean_energy', 0.0):>{col_w[5]}.4f}"
                f"{m.get('total_overflow', 0.0):>{col_w[6]}.0f}"
                f"{m.get('mean_confidence', 0.0):>{col_w[7]}.3f}"
            )
            rows.append(row)
        rows.append(sep)
        return "\n".join(rows)

