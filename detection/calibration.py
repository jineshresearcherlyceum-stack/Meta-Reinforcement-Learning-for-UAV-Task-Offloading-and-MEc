"""
detection/calibration.py
=========================
Perception-Aware CPU Budget Calibration Module.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil

logger = logging.getLogger(__name__)


@dataclass
class ProfileRecord:
    """One profiling measurement from a single inference call."""

    model_name: str
    resolution: Tuple[int, int]
    batch_size: int
    latency_ms: float
    cpu_cycles_estimated: float
    device: str = "cpu"


@dataclass
class CalibrationResult:
    """Fitted calibration model for one backbone."""

    model_name: str
    regressor_type: str
    coefficients: List[float] = field(default_factory=list)
    r_squared: float = 0.0
    records: List[ProfileRecord] = field(default_factory=list)


class InferenceProfiler:
    """Measures inference latency and estimates CPU cycles consumed."""

    def __init__(self, num_warmup_runs: int = 5, num_timed_runs: int = 50) -> None:
        self.num_warmup_runs = num_warmup_runs
        self.num_timed_runs = num_timed_runs
        logger.info(
            "InferenceProfiler | warmup=%d runs=%d",
            num_warmup_runs,
            num_timed_runs,
        )

    def profile(
        self,
        detector: Any,
        resolution: Tuple[int, int],
        batch_size: int = 1,
        device: str = "cpu",
    ) -> ProfileRecord:
        """Profile a detector at the given resolution."""
        if not getattr(detector, "is_loaded", lambda: False)():
            detector.load()

        h, w = resolution
        dummy = np.zeros((h, w, 3), dtype=np.uint8)

        for _ in range(self.num_warmup_runs):
            detector.detect(dummy, frame_id=-1)

        latencies_ms: List[float] = []
        cpu_cycles: List[float] = []
        for run_idx in range(self.num_timed_runs):
            t0 = time.perf_counter()
            result = detector.detect(dummy, frame_id=run_idx)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            cpu_cycles.append(result.cpu_cycles)

        mean_latency = float(np.mean(latencies_ms))
        mean_cycles = float(np.mean(cpu_cycles))
        return ProfileRecord(
            model_name=getattr(detector, "model_name", "unknown"),
            resolution=resolution,
            batch_size=batch_size,
            latency_ms=mean_latency,
            cpu_cycles_estimated=mean_cycles,
            device=device,
        )


class CPUCycleRegressor:
    """Fits a polynomial regression mapping pixel count to CPU cycles."""

    def __init__(self) -> None:
        self._coefficients: np.ndarray = np.array([0.0, 0.0], dtype=np.float64)
        self._model_name = ""
        self._r_squared = 0.0
        self._regressor_type = "polynomial"

    def fit(self, records: List[ProfileRecord], degree: int = 1) -> CalibrationResult:
        """Fit regression model to profiling records."""
        if not records:
            raise ValueError("Cannot fit CPUCycleRegressor with empty records.")

        pixel_counts = np.array(
            [rec.resolution[0] * rec.resolution[1] for rec in records],
            dtype=np.float64,
        )
        targets = np.array(
            [rec.cpu_cycles_estimated for rec in records],
            dtype=np.float64,
        )

        coeffs = np.polyfit(pixel_counts, targets, deg=min(degree, len(records) - 1))
        self._coefficients = coeffs
        self._model_name = records[0].model_name
        self._regressor_type = "polynomial"

        predictions = np.polyval(coeffs, pixel_counts)
        ss_res = float(np.sum((targets - predictions) ** 2))
        ss_tot = float(np.sum((targets - np.mean(targets)) ** 2))
        self._r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

        return CalibrationResult(
            model_name=self._model_name,
            regressor_type=self._regressor_type,
            coefficients=coeffs.tolist(),
            r_squared=self._r_squared,
            records=records,
        )

    def predict(self, resolution: Tuple[int, int]) -> float:
        """Predict CPU cycles for a given resolution."""
        pixel_count = float(resolution[0] * resolution[1])
        return float(np.polyval(self._coefficients, pixel_count))


class CalibrationDatabase:
    """Persistent store for calibration results."""

    VERSION = "1.0"

    def __init__(self, path: Path = Path("datasets/processed/calibration.json")) -> None:
        self.path = Path(path)
        self._data: Dict[str, CalibrationResult] = {}
        logger.info("CalibrationDatabase initialised | path=%s", path)

    def add(self, result: CalibrationResult) -> None:
        """Add or update a calibration result for a given model."""
        self._data[result.model_name] = result

    def get(self, model_name: str) -> Optional[CalibrationResult]:
        """Retrieve the calibration result for a model."""
        return self._data.get(model_name)

    def save(self) -> None:
        """Persist calibration database to JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialisable = {
            "version": self.VERSION,
            "models": {
                name: {
                    "model_name": result.model_name,
                    "regressor_type": result.regressor_type,
                    "coefficients": result.coefficients,
                    "r_squared": result.r_squared,
                    "records": [asdict(rec) for rec in result.records],
                }
                for name, result in self._data.items()
            },
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(serialisable, f, indent=2)
        logger.info("Calibration database saved to %s", self.path)

    def load(self) -> None:
        """Load calibration database from JSON."""
        if not self.path.exists():
            logger.warning("Calibration file not found: %s", self.path)
            return

        with open(self.path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        models = payload.get("models", {})
        self._data = {}
        for name, entry in models.items():
            records = [
                ProfileRecord(
                    model_name=rec["model_name"],
                    resolution=tuple(rec["resolution"]),
                    batch_size=int(rec["batch_size"]),
                    latency_ms=float(rec["latency_ms"]),
                    cpu_cycles_estimated=float(rec["cpu_cycles_estimated"]),
                    device=rec.get("device", "cpu"),
                )
                for rec in entry.get("records", [])
            ]
            self._data[name] = CalibrationResult(
                model_name=entry["model_name"],
                regressor_type=entry.get("regressor_type", "polynomial"),
                coefficients=entry.get("coefficients", []),
                r_squared=float(entry.get("r_squared", 0.0)),
                records=records,
            )
        logger.info("Loaded %d calibration entries from %s", len(self._data), self.path)
