"""
trainer/adapt.py
================
Fast Adaptation Script for New Scenarios.

Overview
--------
Meta-Reinforcement Learning aims to enable fast adaptation of policies to new, unseen domains
with very few samples. This module provides functions to adapt the meta-trained Actor-Critic model
to a specific target environment task (e.g. sudden change of channel configurations or severe MEC server resource loss).

Methodology
-----------
  1. Load meta-initialization model parameters.
  2. Instantiate the target Gymnasium environment with a custom environment config.
  3. Collect trajectory rollouts.
  4. Perform a small number of gradient updates (inner PPO loop adaptation steps).
  5. Save the adapted policy parameters.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
import gymnasium as gym

from models.actor import Actor
from models.critic import Critic
from models.ppo import PPO
from models.replay_buffer import RolloutBuffer
from environment.multi_uav_env import MultiUAVMECEnv, EnvConfig

logger = logging.getLogger(__name__)


class TaskAdaptor:
    """Adapts a meta-trained policy to a specific test environment.

    Parameters
    ----------
    meta_actor_path : Path
        Path to the meta-trained checkpoint (contains actor + critic state dicts).
    meta_critic_path : Path
        Unused (checkpoint contains both; kept for API compatibility).
    device : str
        Device to run adaptation on ('cpu', 'cuda').
    """

    def __init__(
        self,
        meta_actor_path: Path,
        meta_critic_path: Optional[Path] = None,
        device: str = "cpu",
    ) -> None:
        self.meta_actor_path = Path(meta_actor_path)
        device_str = device
        if device_str == "cuda" and not torch.cuda.is_available():
            device_str = "cpu"
        elif device_str == "mps" and not torch.backends.mps.is_available():
            device_str = "cpu"
        self.device = torch.device(device_str)

        # Load checkpoint
        logger.info("Loading meta-checkpoint from: %s", meta_actor_path)
        checkpoint = torch.load(
            self.meta_actor_path,
            map_location=self.device,
            weights_only=False,
        )
        self._actor_state  = checkpoint["actor_state_dict"]
        self._critic_state = checkpoint["critic_state_dict"]
        self.obs_dim = checkpoint["obs_dim"]
        self.act_dim = checkpoint["act_dim"]
        logger.info(
            "TaskAdaptor | obs_dim=%d act_dim=%d | device=%s",
            self.obs_dim, self.act_dim, device,
        )

    def adapt(
        self,
        env: gym.Env,
        num_adaptation_steps: int = 10,
        learning_rate: float = 0.005,
        n_steps: int = 512,
        ppo_epochs: int = 5,
        gamma: float = 0.99,
        lam: float = 0.95,
        actor_hidden_sizes: list = [256, 256],
        critic_hidden_sizes: list = [256, 256],
    ) -> Actor:
        """Run inner-loop adaptation steps on a target environment.

        Parameters
        ----------
        env : gymnasium.Env
            Target environment representing the new task.
        num_adaptation_steps : int
            Number of PPO epochs to perform during adaptation.
        learning_rate : float
            Fine-tuning learning rate.
        n_steps : int
            Number of environment steps to collect for the rollout.
        ppo_epochs : int
            Number of PPO update epochs per rollout.
        gamma : float
            Discount factor.
        lam : float
            GAE lambda.
        actor_hidden_sizes : list
            MLP hidden layer sizes for the actor.
        critic_hidden_sizes : list
            MLP hidden layer sizes for the critic.

        Returns
        -------
        adapted_actor : Actor
            Fine-tuned actor model ready for evaluation.
        """
        # Instantiate actor and critic from meta-weights
        actor = Actor(
            state_dim=self.obs_dim,
            action_dim=self.act_dim,
            hidden_sizes=actor_hidden_sizes,
        ).to(self.device)
        actor.load_state_dict(copy.deepcopy(self._actor_state))

        critic = Critic(
            state_dim=self.obs_dim,
            hidden_sizes=critic_hidden_sizes,
        ).to(self.device)
        critic.load_state_dict(copy.deepcopy(self._critic_state))

        ppo = PPO(
            actor=actor,
            critic=critic,
            lr=learning_rate,
            clip_epsilon=0.2,
            entropy_coef=0.01,
        )
        buffer = RolloutBuffer(capacity=n_steps, state_dim=self.obs_dim, action_dim=self.act_dim)

        logger.info(
            "Adapting policy | n_steps=%d | ppo_epochs=%d | lr=%.4f",
            n_steps, ppo_epochs, learning_rate,
        )

        obs, _ = env.reset()

        # ---- Collect rollout ----
        for step in range(n_steps):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                action, log_prob, _ = actor.get_action(obs_t)
                value = critic(obs_t).squeeze(-1)

            action_np   = action.cpu().numpy().squeeze(0)
            log_prob_v  = float(log_prob.cpu().item()) if log_prob is not None else 0.0
            value_v     = float(value.cpu().item())

            next_obs, reward, terminated, truncated, _ = env.step(action_np)
            done = terminated or truncated

            buffer.store(
                state=obs, action=action_np, log_prob=log_prob_v,
                reward=reward, done=done, value=value_v,
            )
            obs = next_obs
            if done:
                obs, _ = env.reset()

        # Bootstrap
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            last_value = float(critic(obs_t).squeeze().cpu().item())

        buffer.compute_gae_and_returns(last_val=last_value, last_done=False, gamma=gamma, lam=lam)

        # ---- PPO inner-loop adaptation ----
        metrics = ppo.update(buffer, batch_size=64, n_epochs=num_adaptation_steps)
        logger.info(
            "Adaptation complete | actor_loss=%.4f | critic_loss=%.4f | entropy=%.4f",
            metrics["actor_loss"], metrics["critic_loss"], metrics["entropy"],
        )

        return actor

    def save_adapted_actor(self, actor: Actor, save_path: Path) -> None:
        """Save adapted actor weights to disk.

        Parameters
        ----------
        actor : Actor
            The adapted policy.
        save_path : Path
            Destination file path.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"actor_state_dict": actor.state_dict()}, save_path)
        logger.info("Adapted actor saved to: %s", save_path)
