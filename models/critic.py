"""
models/critic.py
=================
Critic Value Network.

Defines the state-value network V_phi(s) using PyTorch.
Given observation vector `s`, the critic outputs a single scalar value estimate
used for Generalized Advantage Estimation (GAE) in PPO updates.
"""

from __future__ import annotations

import logging
from typing import List

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Critic(nn.Module):
    """Value Network (Critic) estimating state value V(s).

    Parameters
    ----------
    state_dim : int
        Dimension of the input state/observation vector.
    hidden_sizes : List[int]
        List of hidden layer dimensions for MLP.
    activation : str
        Activation function string ('tanh', 'relu', 'elu').
    """

    def __init__(
        self,
        state_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.state_dim = state_dim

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
        self.val_layer = nn.Linear(in_dim, 1)

        logger.info(
            "Critic Network built: MLP layers %s | output_dim=1",
            hidden_sizes,
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Compute the estimated state value.

        Parameters
        ----------
        state : torch.Tensor
            Observation tensor of shape (batch_size, state_dim).

        Returns
        -------
        value : torch.Tensor
            Estimated state value V(s) of shape (batch_size, 1).
        """
        features = self.backbone(state)
        value = self.val_layer(features)
        return value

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
