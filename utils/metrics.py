"""
utils/metrics.py
=================
Performance Metrics Calculation and Tracking.

Overview
--------
Provides helper classes to accumulate, track, and aggregate performance metrics
across training epochs, episodes, and tasks. It handles:
  - Metric window averaging (running averages).
  - Saving tabular records to CSV format.
  - Tracking system utility, CPU margin, queues, and latency statistics.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class MetricTracker:
    """Accumulates system performance stats and handles CSV exporting."""

    def __init__(self) -> None:
        self.history: Dict[str, List[float]] = {}
        logger.info("MetricTracker initialized.")

    def log(self, metrics: Dict[str, float]) -> None:
        """Add new observations to history.

        Parameters
        ----------
        metrics : Dict[str, float]
            Map of metric labels to numerical observations.
        """
        for k, v in metrics.items():
            if k not in self.history:
                self.history[k] = []
            self.history[k].append(v)

    def get_average(self, key: str, window: Optional[int] = None) -> float:
        """Compute the average value of a given metric over a specified window.

        Parameters
        ----------
        key : str
            Metric key.
        window : Optional[int]
            Number of recent elements to average. If None, average the entire history.

        Returns
        -------
        avg : float
            Averaged metric value.
        """
        if key not in self.history or len(self.history[key]) == 0:
            return 0.0
        vals = self.history[key]
        if window is not None:
            vals = vals[-window:]
        return float(np.mean(vals))

    def save_to_csv(self, file_path: Path) -> None:
        """Save history logs to a CSV table.

        Parameters
        ----------
        file_path : Path
            Output file destination path.
        """
        if not self.history:
            logger.warning("Tracker is empty. No CSV saved.")
            return

        file_path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self.history.keys())
        n_steps = len(self.history[keys[0]])

        with open(file_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            for idx in range(n_steps):
                row = [self.history[k][idx] for k in keys]
                writer.writerow(row)

        logger.info("Metrics history saved to %s", file_path)
