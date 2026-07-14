"""
trainer/meta_train.py
======================
  - Multi-task validation logging.
  - Save checkpoints at specified iteration frequencies.
"""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
import numpy as np

from tqdm import tqdm
from models.actor import Actor
from models.critic import Critic
from models.ppo import PPO
from models.reptile import ReptileMetaLearner
from models.replay_buffer import RolloutBuffer
from environment.multi_uav_env import MultiUAVMECEnv, EnvConfig, env_config_from_dict
from utils.metrics import MetricTracker
from trainer.evaluate import Evaluator

logger = logging.getLogger(__name__)


def _sample_task_config(base_config: EnvConfig, rng: np.random.Generator) -> EnvConfig:
    """Sample a randomised task configuration from the meta-distribution.

    Varies channel environment, user density, and CPU budget to create
    diverse training tasks for Reptile.

    Parameters
    ----------
    base_config : EnvConfig
        Reference configuration.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    EnvConfig
        Randomised task configuration.
    """
    task_cfg = copy.copy(base_config)
    # Randomly vary arrival rate ±30%
    task_cfg.arrival_rate = float(np.clip(
        base_config.arrival_rate * rng.uniform(0.7, 1.3), 0.1, 2.0
    ))
    # Randomly vary total CPU ±20%
    task_cfg.total_mec_cpu_ghz = float(np.clip(
        base_config.total_mec_cpu_ghz * rng.uniform(0.8, 1.2), 5.0, 40.0
    ))
    # Randomly choose environment type
    task_cfg.environment = rng.choice(["suburban", "urban", "dense_urban"])
    # Randomise seed
    task_cfg.seed = int(rng.integers(0, 100000))
    return task_cfg


class MetaTrainer:
    """Orchestrates meta-training of the UAV-MEC policy.

    Parameters
    ----------
    config : Dict[str, Any]
        Configuration options loaded from config files.
    save_dir : Path
        Directory to store models and checkpoints.
    """

    def __init__(self, config: Dict[str, Any], save_dir: Path) -> None:
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Device
        device_str = config.get("project", {}).get("device", "cpu")
        if device_str == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            device_str = "cpu"
        elif device_str == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS requested but not available. Falling back to CPU.")
            device_str = "cpu"
        self.device = torch.device(device_str)

        # Build base environment config
        self.env_config = env_config_from_dict(config)
        self._rng = np.random.default_rng(self.env_config.seed)

        # Hyperparameters from training config
        meta_cfg = config.get("meta_learning", {})
        ppo_cfg  = config.get("ppo", {})
        act_cfg  = config.get("actor", {})
        cri_cfg  = config.get("critic", {})
        buf_cfg  = config.get("replay_buffer", {})
        train_cfg = config.get("training", {})

        self.meta_iterations    = meta_cfg.get("meta_iterations", 100)
        self.num_tasks          = meta_cfg.get("num_tasks", 20)
        self.task_batch_size    = meta_cfg.get("task_batch_size", 5)
        self.adaptation_steps   = meta_cfg.get("adaptation_steps", 10)
        self.inner_lr           = meta_cfg.get("inner_lr", 0.01)
        self.meta_lr            = meta_cfg.get("meta_lr", 0.001)

        self.ppo_clip           = ppo_cfg.get("clip_epsilon", 0.2)
        self.ppo_gamma          = ppo_cfg.get("gamma", 0.99)
        self.ppo_lam            = ppo_cfg.get("gae_lambda", 0.95)
        self.ppo_entropy        = ppo_cfg.get("entropy_coef", 0.01)
        self.ppo_value_coef     = ppo_cfg.get("value_loss_coef", 0.5)
        self.ppo_max_grad       = ppo_cfg.get("max_grad_norm", 0.5)
        self.ppo_n_steps        = ppo_cfg.get("n_steps", 2048)
        self.ppo_batch_size     = ppo_cfg.get("batch_size", 64)
        self.ppo_n_epochs       = ppo_cfg.get("n_epochs", 10)
        self.ppo_lr             = ppo_cfg.get("learning_rate", 3e-4)

        self.buffer_capacity    = buf_cfg.get("capacity", 100000)
        self.save_frequency     = train_cfg.get("save_frequency", 50000)
        
        # Early Stopping / Validation settings (eval_frequency is in epochs/meta-iterations)
        self.eval_frequency     = train_cfg.get("eval_frequency", 5)
        self.target_accuracy    = train_cfg.get("target_accuracy", 0.90)
        self.patience           = train_cfg.get("patience", 5)
        self.best_val_reward    = -float("inf")
        self.best_acc           = -float("inf")
        self.patience_counter   = 0

        # Derive obs/act dims from a temporary env
        _tmp_env = MultiUAVMECEnv(self.env_config)
        self.obs_dim = _tmp_env.observation_space.shape[0]
        self.act_dim = _tmp_env.action_space.shape[0]
        _tmp_env.close()

        # Model instantiation placeholders (filled in setup())
        self.actor: Optional[Actor] = None
        self.critic: Optional[Critic] = None
        self.meta_learner_actor: Optional[ReptileMetaLearner] = None
        self.meta_learner_critic: Optional[ReptileMetaLearner] = None
        self.metrics = MetricTracker()

        logger.info(
            "MetaTrainer initialised. obs_dim=%d act_dim=%d device=%s | Checkpoints -> %s",
            self.obs_dim, self.act_dim, self.device, save_dir,
        )
        logger.info(
            "Early stopping enabled: patience=%d checks, target_accuracy=%.3f, eval_frequency=%d",
            self.patience, self.target_accuracy, self.eval_frequency
        )

    def setup(self) -> None:
        """Instantiate models, buffers, and optimizer settings."""
        act_cfg = self.config.get("actor", {})
        cri_cfg = self.config.get("critic", {})

        self.actor = Actor(
            state_dim=self.obs_dim,
            action_dim=self.act_dim,
            hidden_sizes=act_cfg.get("hidden_sizes", [256, 256]),
            activation=act_cfg.get("activation", "tanh"),
            log_std_init=act_cfg.get("log_std_init", -0.5),
        ).to(self.device)

        self.critic = Critic(
            state_dim=self.obs_dim,
            hidden_sizes=cri_cfg.get("hidden_sizes", [256, 256]),
            activation=cri_cfg.get("activation", "tanh"),
        ).to(self.device)

        self.meta_learner_actor  = ReptileMetaLearner(self.actor,  self.meta_lr)
        self.meta_learner_critic = ReptileMetaLearner(self.critic, self.meta_lr)

        logger.info("MetaTrainer.setup() complete. Actor and Critic instantiated.")

    def train(self) -> None:
        """Run the full Reptile outer meta-training loop with PPO inner loop."""
        if self.actor is None or self.critic is None:
            self.setup()

        logger.info("Starting meta-training for %d iterations...", self.meta_iterations)
        start_time = time.time()
        global_step = 0

        pbar = tqdm(range(1, self.meta_iterations + 1), desc="Meta-Training")
        for meta_iter in pbar:
            # ---- Sample task batch ----
            task_configs = [
                _sample_task_config(self.env_config, self._rng)
                for _ in range(self.task_batch_size)
            ]

            task_actors  = []
            task_critics = []
            task_rewards = []

            # ---- Inner loop: adapt on each task ----
            inner_pbar = tqdm(task_configs, desc=f"Meta-Iter {meta_iter} Tasks", leave=False)
            for task_cfg in inner_pbar:
                task_actor  = self.meta_learner_actor.get_task_model()
                task_critic = self.meta_learner_critic.get_task_model()

                ppo = PPO(
                    actor=task_actor,
                    critic=task_critic,
                    lr=self.inner_lr,
                    clip_epsilon=self.ppo_clip,
                    entropy_coef=self.ppo_entropy,
                    value_loss_coef=self.ppo_value_coef,
                    max_grad_norm=self.ppo_max_grad,
                )
                buffer = RolloutBuffer(
                    capacity=self.ppo_n_steps,
                    state_dim=self.obs_dim,
                    action_dim=self.act_dim,
                )

                # Collect rollout + adapt
                env = MultiUAVMECEnv(task_cfg)
                ep_reward = self._collect_and_adapt(
                    env, task_actor, task_critic, ppo, buffer,
                    n_steps=self.ppo_n_steps,
                    n_epochs=self.adaptation_steps,
                )
                env.close()
                global_step += self.ppo_n_steps

                task_actors.append(task_actor)
                task_critics.append(task_critic)
                task_rewards.append(ep_reward)

            # ---- Outer Reptile step ----
            self.meta_learner_actor.meta_step(task_actors)
            self.meta_learner_critic.meta_step(task_critics)

            # ---- Logging ----
            avg_reward = float(np.mean(task_rewards))
            self.metrics.log({
                "meta_iter": float(meta_iter),
                "avg_reward": avg_reward,
                "global_step": float(global_step),
            })

            # ---- Validation / Evaluation ----
            val_acc = 0.0
            if meta_iter % self.eval_frequency == 0 or meta_iter == 1:
                val_env = MultiUAVMECEnv(self.env_config)
                evaluator = Evaluator(env=val_env, actor=self.actor, device=self.device)
                
                # Run evaluation (e.g. 2 episodes)
                avg_metrics, _ = evaluator.run_episodes(num_episodes=2)
                val_env.close()
                
                val_acc = avg_metrics["success_rate"]
                val_reward = avg_metrics["mean_reward"]
                val_conf = avg_metrics["mean_confidence"]
                
                logger.info(
                    "Validation at iter %d | success_rate (accuracy)=%.3f | mean_confidence=%.3f | mean_reward=%.2f",
                    meta_iter, val_acc, val_conf, val_reward
                )
                
                # Check for best checkpoint based on validation reward
                if val_reward > self.best_val_reward:
                    self.best_val_reward = val_reward
                    self.best_acc = val_acc
                    self.save_best_checkpoint(meta_iter)
                    self.patience_counter = 0
                else:
                    if meta_iter > 1:
                        self.patience_counter += 1
                
                # Early Stopping checks
                # 1. Target accuracy reached (only check after warmup to allow learning to start)
                if meta_iter >= 15 and val_acc >= self.target_accuracy:
                    logger.info(
                        "Early stopping triggered: Target accuracy %.3f reached after warmup (current: %.3f)",
                        self.target_accuracy, val_acc
                    )
                    break
                
                # 2. Patience exceeded
                if self.patience_counter >= self.patience:
                    logger.info(
                        "Early stopping triggered: Validation reward did not improve for %d validation checks.",
                        self.patience
                    )
                    break

            # Update progress bar
            pbar.set_postfix({
                "reward": f"{avg_reward:.2f}",
                "best_reward": f"{self.best_val_reward:.2f}" if self.best_val_reward > -float("inf") else "N/A",
                "patience": f"{self.patience_counter}/{self.patience}"
            })

            if meta_iter % 50 == 0:
                elapsed = time.time() - start_time
                logger.info(
                    "Meta-iter %5d/%d | avg_reward=%.3f | steps=%d | elapsed=%.1fs",
                    meta_iter, self.meta_iterations, avg_reward, global_step, elapsed,
                )

            # ---- Regular Checkpoint ----
            if meta_iter % max(1, self.meta_iterations // 20) == 0:
                self.save_checkpoint(meta_iter)

        # Final checkpoint
        self.save_checkpoint(meta_iter)
        # Save metrics CSV
        csv_path = self.save_dir.parent / "csv" / "meta_train_metrics.csv"
        self.metrics.save_to_csv(csv_path)
        logger.info("Meta-training complete.")

    def _collect_and_adapt(
        self,
        env: MultiUAVMECEnv,
        actor: Actor,
        critic: Critic,
        ppo: PPO,
        buffer: RolloutBuffer,
        n_steps: int,
        n_epochs: int,
    ) -> float:
        """Collect rollout transitions and perform PPO inner-loop adaptation.

        Parameters
        ----------
        env : MultiUAVMECEnv
            Task environment.
        actor : Actor
            Task-specific actor (deep copy of meta-weights).
        critic : Critic
            Task-specific critic.
        ppo : PPO
            Optimizer for inner-loop adaptation.
        buffer : RolloutBuffer
            Storage for rollout transitions.
        n_steps : int
            Number of environment steps to collect.
        n_epochs : int
            Number of PPO epochs for adaptation.

        Returns
        -------
        float
            Mean episode reward over the rollout.
        """
        buffer.reset()
        obs, _ = env.reset()
        episode_rewards: List[float] = []
        ep_reward = 0.0

        for step in range(n_steps):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                action, log_prob, _ = actor.get_action(obs_t)
                value = critic(obs_t).squeeze(-1)

            action_np = action.cpu().numpy().squeeze(0)
            log_prob_val = float(log_prob.cpu().item()) if log_prob is not None else 0.0
            value_val = float(value.cpu().item())

            next_obs, reward, terminated, truncated, _ = env.step(action_np)
            done = terminated or truncated

            buffer.store(
                state=obs,
                action=action_np,
                log_prob=log_prob_val,
                reward=reward,
                done=done,
                value=value_val,
            )

            ep_reward += reward
            obs = next_obs

            if done:
                episode_rewards.append(ep_reward)
                ep_reward = 0.0
                obs, _ = env.reset()

        # Bootstrap value for last state
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            last_value = float(critic(obs_t).squeeze().cpu().item())

        buffer.compute_gae_and_returns(
            last_val=last_value,
            last_done=False,
            gamma=self.ppo_gamma,
            lam=self.ppo_lam,
        )

        # Inner PPO adaptation
        ppo.update(buffer, self.ppo_batch_size, n_epochs)

        mean_reward = float(np.mean(episode_rewards)) if episode_rewards else ep_reward
        return mean_reward

    def save_checkpoint(self, iteration: int) -> None:
        """Save training states and network weights.

        Parameters
        ----------
        iteration : int
            Current meta-iteration index.
        """
        checkpoint = {
            "iteration": iteration,
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
        }
        ckpt_path = self.save_dir / f"meta_iter_{iteration}.pt"
        torch.save(checkpoint, ckpt_path)
        logger.info("Checkpoint saved: %s", ckpt_path)

    def save_best_checkpoint(self, iteration: int) -> None:
        """Save the best model state so far.

        Parameters
        ----------
        iteration : int
            Current meta-iteration index.
        """
        checkpoint = {
            "iteration": iteration,
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "best_accuracy": self.best_acc,
            "best_val_reward": self.best_val_reward,
        }
        ckpt_path = self.save_dir / "best_checkpoint.pt"
        torch.save(checkpoint, ckpt_path)
        logger.info("Saved new BEST checkpoint: %s (Reward: %.2f, Accuracy: %.3f)", ckpt_path, self.best_val_reward, self.best_acc)
