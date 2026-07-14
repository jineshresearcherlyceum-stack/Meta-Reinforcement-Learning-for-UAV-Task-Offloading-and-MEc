"""
scripts/run_ablation.py
=======================
Ablation Study Execution Framework.

Automates ablation studies to benchmark performance variations:
  - **Proposed**: MetaRL + Perception-Aware CPU Budget Coupling.
  - **Ablation 1**: WITHOUT Meta-Reinforcement Learning (pure PPO).
  - **Ablation 2**: WITHOUT Perception-Aware CPU Coupling (fixed perception load).
  - **Ablation 3**: WITHOUT UAV Mobility (static UAV placements).

Usage
-----
```bash
python scripts/run_ablation.py --config configs/config.yaml
python main.py --mode ablation
```
"""

from __future__ import annotations

import argparse
import copy
import csv
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.config_loader import load_config
from utils.logger import setup_logging
from utils.metrics import MetricTracker
from utils.visualization import plot_ablation_comparison
from environment.multi_uav_env import MultiUAVMECEnv, EnvConfig, env_config_from_dict
from models.actor import Actor
from models.critic import Critic
from models.ppo import PPO
from models.replay_buffer import RolloutBuffer
from trainer.meta_train import MetaTrainer
from trainer.evaluate import Evaluator

logger = logging.getLogger(__name__)


def _collect_rollout(
    env: MultiUAVMECEnv,
    actor: Actor,
    critic: Critic,
    buffer: RolloutBuffer,
    device: torch.device,
    n_steps: int,
    gamma: float,
    lam: float,
) -> float:
    """Collect rollout and compute GAE; return mean episode reward."""
    buffer.reset()
    obs, _ = env.reset()
    ep_reward = 0.0
    episode_rewards: List[float] = []

    for _ in range(n_steps):
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            action, log_prob, _ = actor.get_action(obs_t)
            value = critic(obs_t).squeeze(-1)

        action_np = action.cpu().numpy().squeeze(0)
        log_prob_val = float(log_prob.cpu().item()) if log_prob is not None else 0.0
        value_val = float(value.cpu().item())

        next_obs, reward, terminated, truncated, _ = env.step(action_np)
        done = terminated or truncated

        buffer.store(obs, action_np, log_prob_val, reward, done, value_val)
        ep_reward += reward
        obs = next_obs

        if done:
            episode_rewards.append(ep_reward)
            ep_reward = 0.0
            obs, _ = env.reset()

    with torch.no_grad():
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
        last_value = float(critic(obs_t).squeeze().cpu().item())

    buffer.compute_gae_and_returns(last_val=last_value, last_done=False, gamma=gamma, lam=lam)
    return float(np.mean(episode_rewards)) if episode_rewards else ep_reward


def train_pure_ppo(
    config: Dict[str, Any],
    save_dir: Path,
    n_iterations: int,
) -> Path:
    """Train a standard PPO policy without Reptile meta-learning (Ablation 1)."""
    save_dir.mkdir(parents=True, exist_ok=True)
    device_str = config.get("project", {}).get("device", "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    env_config = env_config_from_dict(config)
    env = MultiUAVMECEnv(env_config)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    act_cfg = config.get("actor", {})
    cri_cfg = config.get("critic", {})
    ppo_cfg = config.get("ppo", {})

    actor = Actor(
        state_dim=obs_dim,
        action_dim=act_dim,
        hidden_sizes=act_cfg.get("hidden_sizes", [256, 256]),
        activation=act_cfg.get("activation", "tanh"),
    ).to(device)
    critic = Critic(
        state_dim=obs_dim,
        hidden_sizes=cri_cfg.get("hidden_sizes", [256, 256]),
        activation=cri_cfg.get("activation", "tanh"),
    ).to(device)

    ppo = PPO(
        actor=actor,
        critic=critic,
        lr=ppo_cfg.get("learning_rate", 3e-4),
        clip_epsilon=ppo_cfg.get("clip_epsilon", 0.2),
        entropy_coef=ppo_cfg.get("entropy_coef", 0.01),
        value_loss_coef=ppo_cfg.get("value_loss_coef", 0.5),
        max_grad_norm=ppo_cfg.get("max_grad_norm", 0.5),
    )

    n_steps = ppo_cfg.get("n_steps", 512)
    buffer = RolloutBuffer(capacity=n_steps, state_dim=obs_dim, action_dim=act_dim)
    metrics = MetricTracker()

    for it in range(1, n_iterations + 1):
        avg_reward = _collect_rollout(
            env, actor, critic, buffer, device, n_steps,
            gamma=ppo_cfg.get("gamma", 0.99),
            lam=ppo_cfg.get("gae_lambda", 0.95),
        )
        ppo.update(buffer, ppo_cfg.get("batch_size", 64), ppo_cfg.get("n_epochs", 10))
        metrics.log({"iteration": float(it), "avg_reward": avg_reward})

        if it % max(1, n_iterations // 5) == 0:
            logger.info("Pure PPO iter %d/%d | avg_reward=%.3f", it, n_iterations, avg_reward)

    ckpt_path = save_dir / "pure_ppo_final.pt"
    torch.save(
        {
            "iteration": n_iterations,
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        },
        ckpt_path,
    )
    env.close()
    logger.info("Pure PPO checkpoint saved: %s", ckpt_path)
    return ckpt_path


def evaluate_checkpoint(
    config: Dict[str, Any],
    checkpoint_path: Path,
    env_config_override: Dict[str, Any] | None = None,
    num_episodes: int = 5,
) -> Dict[str, float]:
    """Load checkpoint and evaluate mean reward and success rate."""
    device_str = config.get("project", {}).get("device", "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    env_config = env_config_from_dict(config)
    if env_config_override:
        for key, value in env_config_override.items():
            if hasattr(env_config, key):
                setattr(env_config, key, value)

    env = MultiUAVMECEnv(env_config)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    actor = Actor(
        state_dim=checkpoint["obs_dim"],
        action_dim=checkpoint["act_dim"],
        hidden_sizes=config.get("actor", {}).get("hidden_sizes", [256, 256]),
    ).to(device)
    actor.load_state_dict(checkpoint["actor_state_dict"])

    evaluator = Evaluator(env=env, actor=actor, device=str(device))
    avg_metrics, _ = evaluator.run_episodes(num_episodes=num_episodes)
    env.close()
    return avg_metrics


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="UAV-MEC Ablation Study Script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the master config file",
    )
    parser.add_argument(
        "--meta-iterations",
        type=int,
        default=50,
        help="Meta-training iterations for proposed method (default: 50 for ablation)",
    )
    parser.add_argument(
        "--ppo-iterations",
        type=int,
        default=50,
        help="PPO iterations for no-meta ablation",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Evaluation episodes per variant",
    )
    return parser.parse_args()


def main() -> None:
    """Main ablation testing execution workflow."""
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)

    outputs_dir = Path(config.get("paths", {}).get("outputs", "outputs"))
    setup_logging(level="INFO", log_file=outputs_dir / "logs" / "ablation.log")

    ablation_dir = outputs_dir / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = Path(config.get("paths", {}).get("csv", "outputs/csv"))
    plots_dir = Path(config.get("paths", {}).get("plots", "outputs/plots"))
    csv_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ablation_config = copy.deepcopy(config)
    ablation_config.setdefault("meta_learning", {})["meta_iterations"] = args.meta_iterations

    results: Dict[str, Dict[str, float]] = {}

    logger.info("=== Ablation: Proposed (MetaRL + Perception Coupling) ===")
    # Ensure proposed_ckpt is defined even if meta‑learning was skipped
    if args.meta_iterations == 0:
        proposed_ckpt = Path('outputs/ablation/proposed/meta_iter_1.pt')
    # Only run the meta‑learning block if meta‑iterations > 0
    if args.meta_iterations > 0:
        meta_save = ablation_dir / "proposed"
        meta_trainer = MetaTrainer(config=ablation_config, save_dir=meta_save)
        meta_trainer.setup()
        meta_trainer.train()
        proposed_ckpt = meta_save / f"meta_iter_{args.meta_iterations}.pt"
        if not proposed_ckpt.exists():
            ckpts = sorted(meta_save.glob("meta_iter_*.pt"))
            proposed_ckpt = ckpts[-1] if ckpts else proposed_ckpt
        results["proposed_meta_rl"] = evaluate_checkpoint(
            config, proposed_ckpt, num_episodes=args.eval_episodes
        )

    logger.info("=== Ablation 1: Pure PPO (No Meta-RL) ===")
    pure_ckpt = train_pure_ppo(config, ablation_dir / "no_meta_ppo", args.ppo_iterations)
    results["no_meta_ppo"] = evaluate_checkpoint(
        config, pure_ckpt, num_episodes=args.eval_episodes
    )

    logger.info("=== Ablation 2: Fixed Perception CPU (No Coupling) ===")
    fixed_perception_override = {
        "fixed_perception_load_ghz": config.get("perception", {}).get(
            "perception_cpu_reserve_ghz", 2.0
        ),
    }
    results["no_perception_coupling"] = evaluate_checkpoint(
        config,
        proposed_ckpt,
        env_config_override=fixed_perception_override,
        num_episodes=args.eval_episodes,
    )

    logger.info("=== Ablation 3: Static UAVs (No Mobility) ===")
    static_uav_override = {"static_uavs": True}
    results["no_uav_mobility"] = evaluate_checkpoint(
        config,
        proposed_ckpt,
        env_config_override=static_uav_override,
        num_episodes=args.eval_episodes,
    )

    ablation_csv = csv_dir / "ablation_results.csv"
    with open(ablation_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["variant"] + sorted({k for v in results.values() for k in v.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for variant, metrics in results.items():
            writer.writerow({"variant": variant, **metrics})

    plot_ablation_comparison(results, plots_dir / "ablation_comparison.png")

    logger.info("Ablation studies complete. Results:")
    for name, metrics in results.items():
        logger.info("  %s: reward=%.3f success=%.3f",
                    name, metrics.get("mean_reward", 0), metrics.get("success_rate", 0))
    logger.info("CSV: %s | Plot: %s", ablation_csv, plots_dir / "ablation_comparison.png")


if __name__ == "__main__":
    main()
