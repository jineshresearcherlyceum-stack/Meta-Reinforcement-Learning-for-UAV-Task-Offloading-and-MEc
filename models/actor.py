"""
models/actor.py
================
Actor Policy Network.

Research Formulation
--------------------
Defines the continuous policy network π_θ(a | s) using PyTorch.
Given observation vector `s`, the actor outputs:
  - Mean values (mu) of the Gaussian distribution for each action component.
  - Log standard deviation (log_std) of the action distributions.

The actions represent:
  - UAV flight velocity command vectors (vx, vy, vz).
  - Continuous allocations for offloading fractions and CPU resources.
"""

from __future__ import annotations

import logging
from typing import List, Tuple, Union, Optional

import torch
import torch.nn as nn
from torch.distributions import Normal

logger = logging.getLogger(__name__)


class Actor(nn.Module):
    """Gaussian Policy Network (Actor) for continuous action spaces.

    Parameters
    ----------
    state_dim : int
        Dimension of the input state/observation vector.
    action_dim : int
        Dimension of the action space.
    hidden_sizes : List[int]
        List of hidden layer dimensions for MLP.
    activation : str
        Activation function string ('tanh', 'relu', 'elu').
    log_std_init : float
        Initial log standard deviation for action exploration.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "tanh",
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Map activation functions
        act_fn = self._get_activation(activation)

        # Build network layers
        layers: List[nn.Module] = []
        in_dim = state_dim
        for h_dim in hidden_sizes:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(act_fn)
            in_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.mu_layer = nn.Linear(in_dim, action_dim)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

        logger.info(
            "Actor Network built: MLP layers %s | output_dim=%d",
            hidden_sizes,
            action_dim,
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the mean and standard deviation of the action distribution.

        Parameters
        ----------
        state : torch.Tensor
            Observation tensor of shape (batch_size, state_dim).

        Returns
        -------
        mu : torch.Tensor
            Mean of action distribution of shape (batch_size, action_dim).
        std : torch.Tensor
            Std deviation of action distribution of shape (batch_size, action_dim).
        """
        features = self.backbone(state)
        mu = torch.tanh(self.mu_layer(features))  # Constrain actions to [-1, 1]
        std = torch.exp(self.log_std)
        return mu, std

    def get_action(
        self, state: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Sample action from the policy.

        Parameters
        ----------
        state : torch.Tensor
            Observation tensor.
        deterministic : bool
            If True, return mean action without noise.

        Returns
        -------
        action : torch.Tensor
            Sampled action tensor.
        log_prob : Optional[torch.Tensor]
            Log probability of the sampled action under the distribution.
        entropy : Optional[torch.Tensor]
            Entropy of the action distribution.
        """
        mu, std = self.forward(state)
        if deterministic:
            return mu, None, None
        else:
            dist = Normal(mu, std)
            action = dist.rsample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return action, log_prob, entropy

    def evaluate_actions(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log-prob and entropy of given actions for PPO updates.

        Parameters
        ----------
        state : torch.Tensor
            Batch of observations, shape (batch_size, state_dim).
        action : torch.Tensor
            Batch of actions to evaluate, shape (batch_size, action_dim).

        Returns
        -------
        log_prob : torch.Tensor
            Sum log-probability of actions under current policy, shape (batch_size,).
        entropy : torch.Tensor
            Per-sample entropy of action distribution, shape (batch_size,).
        """
        mu, std = self.forward(state)
        dist = Normal(mu, std)
        # Sum log-prob over action dimensions
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy

    def _get_activation(self, name: str) -> nn.Module:
        """Helper to retrieve activation class by name."""
        name_lower = name.lower()
        if name_lower == "tanh":
            return nn.Tanh()
        elif name_lower == "relu":
            return nn.ReLU()
        elif name_lower == "elu":
            return nn.ELU()
        else:
            raise ValueError(f"Unsupported activation: {name}")
