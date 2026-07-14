"""
models/ppo.py
==============
Proximal Policy Optimization (PPO) Update Pipeline.

Overview
--------
This module implements the PPO policy optimization steps. It optimizes Actor and Critic networks
using mini-batches generated from a `RolloutBuffer`.
The objective is to maximize policy clip utility while minimizing value loss and regularizing via entropy.

Features
--------
  - Policy clipping loss with PPO ratio r_t(θ).
  - Generalized Advantage Estimations (GAE) baseline reduction.
  - Value function clipping.
  - Entropy-based exploration scaling.
  - Global gradient clipping to prevent network divergence.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from models.actor import Actor
from models.critic import Critic
from models.replay_buffer import RolloutBuffer

logger = logging.getLogger(__name__)


class PPO:
    """Handles network optimization step loops for Actor and Critic.

    Parameters
    ----------
    actor : Actor
        Policy network.
    critic : Critic
        Value network.
    lr : float
        Learning rate.
    clip_epsilon : float
        PPO policy clipping ratio ε.
    entropy_coef : float
        Entropy loss coefficient.
    value_loss_coef : float
        Value loss weight coefficient.
    max_grad_norm : float
        Maximum gradient norm constraint.
    normalize_advantages : bool
        Whether to normalise advantages within each mini-batch.
    """

    def __init__(
        self,
        actor: Actor,
        critic: Critic,
        lr: float = 3e-4,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        normalize_advantages: bool = True,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        logger.info(
            "PPO Initialised: lr=%.2e | clip=%.2f | entropy=%.4f",
            lr,
            clip_epsilon,
            entropy_coef,
        )

    def update(self, buffer: RolloutBuffer, batch_size: int, n_epochs: int) -> Dict[str, float]:
        """Perform PPO gradient update steps.

        Iterates over the dataset stored in the buffer for `n_epochs` epochs, sampling
        minibatches to calculate policy gradient loss and update weights.

        Parameters
        ----------
        buffer : RolloutBuffer
            Rollout storage of transitions.
        batch_size : int
            Size of mini-batches for update.
        n_epochs : int
            Number of update iterations (epochs) over the dataset.

        Returns
        -------
        metrics : Dict[str, float]
            Aggregated metric averages for Actor Loss, Critic Loss, Entropy, and KL divergence.
        """
        device = next(self.actor.parameters()).device

        # Accumulate metrics over all epochs and batches
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        num_updates = 0

        for epoch in range(n_epochs):
            for batch in buffer.get_batches(batch_size):
                states_np, actions_np, old_log_probs_np, returns_np, advantages_np, values_np = batch

                # Convert to tensors
                states      = torch.FloatTensor(states_np).to(device)
                actions     = torch.FloatTensor(actions_np).to(device)
                old_log_probs = torch.FloatTensor(old_log_probs_np).to(device)
                returns     = torch.FloatTensor(returns_np).to(device)
                advantages  = torch.FloatTensor(advantages_np).to(device)
                old_values  = torch.FloatTensor(values_np).to(device)

                # Normalise advantages within mini-batch
                if self.normalize_advantages and advantages.std() > 1e-8:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ---- Actor (Policy) Loss ----
                new_log_probs, entropy = self.actor.evaluate_actions(states, actions)

                # PPO probability ratio r_t(θ) = π_new / π_old
                ratio = torch.exp(new_log_probs - old_log_probs)

                # Clipped surrogate objective
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()

                # ---- Critic (Value) Loss with clipping ----
                new_values = self.critic(states).squeeze(-1)
                # Value function clipping (stabilises training)
                values_clipped = old_values + torch.clamp(
                    new_values - old_values, -self.clip_epsilon, self.clip_epsilon
                )
                critic_loss_unclipped = (new_values - returns).pow(2)
                critic_loss_clipped   = (values_clipped - returns).pow(2)
                critic_loss = self.value_loss_coef * torch.max(
                    critic_loss_unclipped, critic_loss_clipped
                ).mean()

                # ---- Total Loss ----
                total_loss = actor_loss + critic_loss

                # ---- Gradient Update ----
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                self.critic_optimizer.step()

                # Accumulate metrics
                with torch.no_grad():
                    approx_kl = (old_log_probs - new_log_probs).mean().item()
                total_actor_loss  += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy     += entropy.mean().item()
                total_kl          += approx_kl
                num_updates       += 1

        if num_updates == 0:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}

        return {
            "actor_loss":  total_actor_loss  / num_updates,
            "critic_loss": total_critic_loss / num_updates,
            "entropy":     total_entropy     / num_updates,
            "approx_kl":   total_kl          / num_updates,
        }
