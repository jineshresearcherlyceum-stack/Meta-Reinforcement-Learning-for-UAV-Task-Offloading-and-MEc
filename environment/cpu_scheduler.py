"""
environment/cpu_scheduler.py
=============================
Perception-aware MEC CPU scheduler.

The scheduler enforces the manuscript's perception-aware CPU coupling constraint:
  C_perception + Σ_k C_task,k ≤ C_total

The controller decides how much CPU is reserved for detection and how much is
left for offloaded UE tasks. The task allocations are then scaled according to
agent-provided fractions while respecting the total available budget.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from environment.task_generator import Task

logger = logging.getLogger(__name__)


@dataclass
class CPUAllocation:
    """CPU allocation decision for one time slot."""

    task_allocations: Dict[int, float] = field(default_factory=dict)
    perception_allocation_ghz: float = 0.0
    total_used_ghz: float = 0.0
    is_feasible: bool = True
    overflow_tasks: List[int] = field(default_factory=list)


@dataclass
class SchedulerMetrics:
    """Per-slot scheduler metrics used by the environment and reward function."""

    cpu_utilisation_ratio: float = 0.0
    perception_ratio: float = 0.0
    num_allocated_tasks: int = 0
    num_starved_tasks: int = 0
    avg_completion_time_s: float = 0.0


class CPUScheduler:
    """Perception-aware MEC CPU resource scheduler."""

    def __init__(
        self,
        total_mec_cpu_ghz: float = 20.0,
        perception_cpu_reserve_ghz: float = 2.0,
        max_cpu_per_task_ghz: float = 5.0,
        granularity_ghz: float = 0.1,
    ) -> None:
        self.total_mec_cpu_ghz = float(total_mec_cpu_ghz)
        self.perception_cpu_reserve_ghz = float(perception_cpu_reserve_ghz)
        self.max_cpu_per_task_ghz = float(max_cpu_per_task_ghz)
        self.granularity_ghz = float(granularity_ghz)
        self._last_allocation: Optional[CPUAllocation] = None
        self._last_metrics: Optional[SchedulerMetrics] = None

        logger.info(
            "CPUScheduler | C_total=%.1f GHz | C_perception_min=%.1f GHz",
            self.total_mec_cpu_ghz,
            self.perception_cpu_reserve_ghz,
        )

    def reset(self) -> None:
        """Reset scheduler state at episode start."""
        self._last_allocation = None
        self._last_metrics = None
        logger.debug("CPUScheduler reset.")

    def allocate(
        self,
        tasks: List[Task],
        cpu_fractions: np.ndarray,
        perception_load_ghz: float,
    ) -> Tuple[CPUAllocation, SchedulerMetrics]:
        """Allocate CPU subject to the perception-aware budget coupling constraint."""
        c_perception = max(float(perception_load_ghz), self.perception_cpu_reserve_ghz)
        c_perception = min(c_perception, self.total_mec_cpu_ghz)
        c_avail = max(self.total_mec_cpu_ghz - c_perception, 0.0)

        allocation = CPUAllocation(perception_allocation_ghz=c_perception)
        if not tasks:
            allocation.total_used_ghz = c_perception
            allocation.is_feasible = True
            metrics = SchedulerMetrics(
                cpu_utilisation_ratio=c_perception / self.total_mec_cpu_ghz,
                perception_ratio=c_perception / self.total_mec_cpu_ghz,
            )
            self._last_allocation = allocation
            self._last_metrics = metrics
            return allocation, metrics

        n_tasks = len(tasks)
        fracs = np.zeros(n_tasks, dtype=np.float64)
        if isinstance(cpu_fractions, np.ndarray):
            fracs[: min(n_tasks, len(cpu_fractions))] = np.clip(cpu_fractions[: min(n_tasks, len(cpu_fractions))], 0.0, 1.0)
        else:
            fracs[:] = np.clip(np.asarray(cpu_fractions, dtype=np.float64), 0.0, 1.0)[:n_tasks]

        if np.isclose(fracs.sum(), 0.0):
            raw_allocs_ghz = np.full(n_tasks, c_avail / max(n_tasks, 1), dtype=np.float64)
        else:
            raw_allocs_ghz = (fracs / fracs.sum()) * c_avail

        raw_allocs_ghz = np.clip(raw_allocs_ghz, 0.0, self.max_cpu_per_task_ghz)
        if raw_allocs_ghz.sum() > c_avail + 1e-9:
            raw_allocs_ghz = raw_allocs_ghz * (c_avail / raw_allocs_ghz.sum())

        quantised = np.floor(raw_allocs_ghz / self.granularity_ghz) * self.granularity_ghz
        quantised = np.clip(quantised, 0.0, self.max_cpu_per_task_ghz)

        task_allocs: Dict[int, float] = {}
        overflow_tasks: List[int] = []
        completion_times: List[float] = []
        num_starved = 0
        for idx, task in enumerate(tasks):
            alloc_ghz = float(quantised[idx])
            if alloc_ghz < self.granularity_ghz:
                alloc_ghz = 0.0
                overflow_tasks.append(task.task_id)
                num_starved += 1
            task_allocs[task.task_id] = alloc_ghz
            if alloc_ghz > 0.0:
                completion_times.append(self.estimate_completion_time(task, alloc_ghz))

        total_task_cpu = sum(task_allocs.values())
        total_used = c_perception + total_task_cpu
        allocation.task_allocations = task_allocs
        allocation.total_used_ghz = total_used
        allocation.is_feasible = total_used <= self.total_mec_cpu_ghz + 1e-6
        allocation.overflow_tasks = overflow_tasks

        metrics = SchedulerMetrics(
            cpu_utilisation_ratio=total_used / self.total_mec_cpu_ghz,
            perception_ratio=c_perception / self.total_mec_cpu_ghz,
            num_allocated_tasks=n_tasks - num_starved,
            num_starved_tasks=num_starved,
            avg_completion_time_s=float(np.mean(completion_times)) if completion_times else 0.0,
        )
        self._last_allocation = allocation
        self._last_metrics = metrics
        return allocation, metrics

    def estimate_completion_time(self, task: Task, allocated_cpu_ghz: float) -> float:
        """Estimate CPU completion time using the manuscript's cycle-based model."""
        if allocated_cpu_ghz <= 0.0:
            return float("inf")
        f_hz = allocated_cpu_ghz * 1.0e9
        return float(task.cpu_cycles / f_hz)

    def available_task_budget(self, perception_load_ghz: float) -> float:
        """Return the task CPU budget remaining after reserving perception CPU."""
        c_perception = max(float(perception_load_ghz), self.perception_cpu_reserve_ghz)
        c_perception = min(c_perception, self.total_mec_cpu_ghz)
        return max(self.total_mec_cpu_ghz - c_perception, 0.0)

    @property
    def last_allocation(self) -> Optional[CPUAllocation]:
        """Return the most recent CPU allocation."""
        return self._last_allocation

    @property
    def last_metrics(self) -> Optional[SchedulerMetrics]:
        """Return the most recent scheduler metrics."""
        return self._last_metrics
