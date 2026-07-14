"""
models/reptile.py
==================
First-Order Meta-Reinforcement Learning (Reptile).

Overview
--------
This module implements the Reptile meta-learning algorithm (Nichol et al., 2018).
Reptile is designed to learn a set of initial weights (θ) for the Actor and Critic
such that a small number of gradient steps (adaptation steps) on a *new task* (e.g. changing channel,
varying CPU loads, different UAV numbers) yields rapid convergence.

Reptile Outer Loop Optimization
------------------------------
For each meta-iteration:
  1. Sample a batch of tasks.
  2. For each task:
     a. Initialise task-specific policy weights φ_i with current meta-weights θ.
     b. Perform K inner-loop adaptation steps (using custom PPO updates on task rollouts).
     c. Yield updated task weights φ_i_adapted.
First‑Order Meta‑Reinforcement Learning (Reptile).

Implements the Reptile algorithm (Nichol et al., 2018) for rapid adaptation.
"""

from __future__ import annotations

import copy
import logging
from typing import List, Dict, Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ReptileMetaLearner:
    """Reptile meta‑learning orchestrator.

    Parameters
    ----------
    meta_model : nn.Module
        The base model (e.g., Actor or Critic) whose parameters are meta‑trained.
    meta_lr : float, optional
        Outer‑loop learning rate β. Default = 1e‑3.
    """

    def __init__(self, meta_model: nn.Module, meta_lr: float = 1e-3) -> None:
        self.meta_model = meta_model
        self.meta_lr = meta_lr
        logger.info(
            "ReptileMetaLearner initialised: outer_lr=%.4f | model=%s",
            meta_lr,
            meta_model.__class__.__name__,
        )

    def get_task_model(self) -> nn.Module:
        """Return a deep copy of the current meta‑model for a new task.

        The copy is used for inner‑loop adaptation (PPO updates) and is
        independent of other tasks.
        """
        return copy.deepcopy(self.meta_model)

    def meta_step(self, task_models: List[nn.Module]) -> None:
        """Perform the outer‑loop Reptile update.

        θ_new = θ + β * (1/N) * Σ_i (φ_i - θ)

        Parameters
        ----------
        task_models : List[nn.Module]
            List of task‑specific models after inner‑loop adaptation. All
            models must share the same architecture as ``self.meta_model``.
        """
        if not task_models:
            logger.warning("meta_step called with empty task_models list.")
            return

        n_tasks = len(task_models)
        # Mapping from name -> meta parameter tensor
        meta_params = dict(self.meta_model.named_parameters())

        with torch.no_grad():
            for name, param in meta_params.items():
                # Stack the adapted parameters from each task model by name
                adapted = torch.stack(
                    [dict(m.named_parameters())[name].data for m in task_models], dim=0
                )
                avg_adapted = adapted.mean(dim=0)
                # Reptile update: θ ← θ + β * (avg_adapted - θ)
                param.data.add_(self.meta_lr * (avg_adapted - param.data))

        logger.debug("Reptile meta_step complete: %d task models, beta=%.4f", n_tasks, self.meta_lr)

    def state_dict(self) -> Dict[str, Any]:
        """Return the state dict of the meta model for checkpointing."""
        return self.meta_model.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load a previously saved state dict into the meta model."""
        self.meta_model.load_state_dict(state_dict)
        logger.info("ReptileMetaLearner state dict loaded.")
