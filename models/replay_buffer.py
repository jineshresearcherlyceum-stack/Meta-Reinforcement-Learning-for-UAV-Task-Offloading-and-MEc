"""
models/replay_buffer.py
========================
On-Policy Replay Buffer for PPO.

Overview
--------
This module defines an on-policy rollout buffer used to store trajectory transitions
collected by the UAV agents during env interaction steps.
The buffer is cleared after every policy update (on-policy optimization requirement of PPO).

Attributes Stored
-----------------
  - Observations / states
  - Actions
  - Log probabilities of actions under current policy
  - Rewards
  - Done flags
  - Value estimates (from the Critic)
  - Advantage estimates (after GAE calculation)
  - Target value returns (discounted sum of rewards)
"""

from __future__ import annotations

import logging
from typing import Dict, Generator, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class RolloutBuffer:
    """Buffer to store on-policy rollout transitions.

    Parameters
    ----------
    capacity : int
        Maximum size of the buffer (number of transitions).
    state_dim : int
        Dimension of observations.
    action_dim : int
        Dimension of action space.
    """

    def __init__(self, capacity: int, state_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.log_probs = np.zeros(capacity, dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.advantages = np.zeros(capacity, dtype=np.float32)
        self.returns = np.zeros(capacity, dtype=np.float32)

        self.ptr: int = 0
        self.is_full: bool = False
        logger.info("RolloutBuffer initialised with capacity: %d", capacity)

    def reset(self) -> None:
        """Clear the buffer pointers."""
        self.ptr = 0
        self.is_full = False
        logger.debug("RolloutBuffer reset.")

    def store(
        self,
        state: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        """Store a single transition.

        Parameters
        ----------
        state : np.ndarray
            Observation vector.
        action : np.ndarray
            Action vector.
        log_prob : float
            Log probability under current policy.
        reward : float
            Transition reward.
        done : bool
            Episode completion flag.
        value : float
            Critic value prediction.
        """
        if self.ptr >= self.capacity:
            self.is_full = True
            logger.warning("RolloutBuffer overflow, transition dropped.")
            return

        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value

        self.ptr += 1
        if self.ptr == self.capacity:
            self.is_full = True

    def compute_gae_and_returns(
        self, last_val: float, last_done: bool, gamma: float = 0.99, lam: float = 0.95
    ) -> None:
        """Calculate Generalized Advantage Estimation (GAE) and target returns.

        Uses the backward-pass recursive formulation:
            δ_t = r_t + γ · V(s_{t+1}) · (1 - done_t) - V(s_t)
            A_t = δ_t + γ · λ · A_{t+1} · (1 - done_t)
            G_t = A_t + V(s_t)

        Parameters
        ----------
        last_val : float
            Bootstrap value estimate V(s_{T+1}) from the critic.
        last_done : bool
            Whether the last step was a terminal state.
        gamma : float
            Discount factor γ.
        lam : float
            GAE lambda parameter λ.
        """
        n = self.ptr
        gae = 0.0
        next_value = last_val
        next_done = float(last_done)

        for t in reversed(range(n)):
            current_done = float(self.dones[t])
            # TD residual
            delta = (
                self.rewards[t]
                + gamma * next_value * (1.0 - current_done)
                - self.values[t]
            )
            # GAE recursion
            gae = delta + gamma * lam * (1.0 - current_done) * gae
            self.advantages[t] = gae

            # Update for previous step
            next_value = self.values[t]
            next_done = current_done

        # Target returns = advantages + value baselines
        self.returns[:n] = self.advantages[:n] + self.values[:n]
        logger.debug("GAE computed for %d steps.", n)

    def get_batches(
        self, batch_size: int
    ) -> Generator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None]:
        """Generate shuffled minibatches from rollout memory.

        Yields
        ------
        states, actions, old_log_probs, returns, advantages, values
        """
        assert self.ptr > 0, "Cannot get batches from empty buffer"
        indices = np.arange(self.ptr)
        np.random.shuffle(indices)

        for start_idx in range(0, self.ptr, batch_size):
            batch_indices = indices[start_idx : start_idx + batch_size]
            yield (
                self.states[batch_indices],
                self.actions[batch_indices],
                self.log_probs[batch_indices],
                self.returns[batch_indices],
                self.advantages[batch_indices],
                self.values[batch_indices],
            )
