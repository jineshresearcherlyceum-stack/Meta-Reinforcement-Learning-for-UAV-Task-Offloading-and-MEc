"""
detection/detector.py
=====================
Perception module: wraps an object detection backbone (e.g., YOLOv8, Faster R-CNN)
to provide per-frame detections and derive CPU load metrics that feed into the
Perception-Aware CPU Budget Coupling mechanism.

Research Context
----------------
In the proposed framework, each UAV streams aerial imagery to a MEC server.
The detection pipeline consumes a non-trivial fraction of the MEC CPU budget.
This module exposes:
  - A unified ``Detector`` interface so different backends can be swapped.
  - A ``PerceptionLoad`` dataclass that reports inference time, CPU cycles
    consumed, and detection confidence — fed into the reward and state builder.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    """Single object detection result from one frame."""
    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str = "unknown"


@dataclass
class PerceptionLoad:
    """CPU and accuracy metrics produced by one inference call."""
    inference_time_ms: float = 0.0
    cpu_cycles: float = 0.0
    num_detections: int = 0
    mean_confidence: float = 0.0
    frame_id: int = 0
    detections: List[Detection] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Abstract Detector Interface
# ---------------------------------------------------------------------------


class BaseDetector(ABC):
    """Abstract base class that every detection backend must implement."""

    def __init__(
        self,
        model_name: str,
        confidence_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = device
        self._is_loaded: bool = False
        logger.info(
            "Initialising %s detector (device=%s, conf=%.2f)",
            model_name, device, confidence_threshold,
        )

    @abstractmethod
    def load(self, weights_path: Optional[Path] = None) -> None: ...

    @abstractmethod
    def detect(self, frame: np.ndarray, frame_id: int = 0) -> PerceptionLoad: ...

    @abstractmethod
    def estimate_cpu_cycles(self, resolution: Tuple[int, int]) -> float: ...

    def is_loaded(self) -> bool:
        return self._is_loaded

    def warm_up(self, resolution: Tuple[int, int] = (640, 640)) -> None:
        """Run one dummy inference to warm up the model."""
        dummy = np.zeros((*resolution, 3), dtype=np.uint8)
        self.detect(dummy, frame_id=-1)
        logger.debug("Detector warm-up completed for resolution %s.", resolution)


# ---------------------------------------------------------------------------
# YOLOv8 Detector
# ---------------------------------------------------------------------------


class YOLOv8Detector(BaseDetector):
    """YOLOv8-based detector using the ``ultralytics`` package.

    Falls back gracefully if ultralytics is not installed, returning
    zero-detection PerceptionLoad objects (for CI / unit-test environments).
    """

    # Approximate CPU cycles per pixel for YOLOv8n (calibrated empirically)
    _CYCLES_PER_PIXEL: float = 500.0

    def __init__(
        self,
        model_name: str = "yolov8n",
        confidence_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        super().__init__(model_name, confidence_threshold, device)
        self._model = None
        self._cpu_cycles_coeff: float = self._CYCLES_PER_PIXEL

    def load(self, weights_path: Optional[Path] = None) -> None:
        """Load YOLOv8 weights using the ultralytics package.

        Parameters
        ----------
        weights_path : Optional[Path]
            Path to a custom .pt weights file. If None, uses pretrained model.
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.warning(
                "ultralytics not installed. YOLOv8Detector will return mock detections. "
                "Install with: pip install ultralytics"
            )
            self._is_loaded = True  # Allow graceful fallback
            return

        if weights_path is not None and Path(weights_path).exists():
            self._model = YOLO(str(weights_path))
        else:
            self._model = YOLO(f"{self.model_name}.pt")  # downloads pretrained weights

        self._model.to(self.device)
        self._is_loaded = True
        logger.info("YOLOv8Detector loaded: model=%s | device=%s", self.model_name, self.device)

    def detect(self, frame: np.ndarray, frame_id: int = 0) -> PerceptionLoad:
        """Run YOLOv8 inference on a single frame.

        Parameters
        ----------
        frame : np.ndarray
            Input image, shape (H, W, C), RGB uint8.
        frame_id : int
            Sequential frame identifier.

        Returns
        -------
        PerceptionLoad
            Inference statistics and detections.
        """
        if not self._is_loaded:
            self.load()

        t_start = time.perf_counter()
        detections: List[Detection] = []
        cpu_freq_mhz = psutil.cpu_freq()
        cpu_freq_hz = cpu_freq_mhz.current * 1e6 if cpu_freq_mhz else 2.0e9

        if self._model is None:
            # Graceful fallback — mock PerceptionLoad
            t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            cpu_cycles = cpu_freq_hz * t_elapsed_ms / 1000.0
            return PerceptionLoad(
                inference_time_ms=t_elapsed_ms,
                cpu_cycles=cpu_cycles,
                num_detections=0,
                mean_confidence=0.0,
                frame_id=frame_id,
                detections=[],
            )

        # Real YOLOv8 inference
        results = self._model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
            device=self.device,
        )
        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        cpu_cycles = cpu_freq_hz * t_elapsed_ms / 1000.0

        confidences: List[float] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
                xyxy = box.xyxy[0].tolist()
                name = result.names.get(cls, "unknown") if hasattr(result, "names") else "unknown"
                detections.append(Detection(
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    confidence=conf,
                    class_id=cls,
                    class_name=name,
                ))
                confidences.append(conf)

        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return PerceptionLoad(
            inference_time_ms=t_elapsed_ms,
            cpu_cycles=cpu_cycles,
            num_detections=len(detections),
            mean_confidence=mean_conf,
            frame_id=frame_id,
            detections=detections,
        )

    def estimate_cpu_cycles(self, resolution: Tuple[int, int]) -> float:
        """Estimate CPU cycles required for one inference at given resolution.

        Uses a linear pixel-count model: cycles = coeff × H × W.

        Parameters
        ----------
        resolution : Tuple[int, int]
            Frame resolution (H, W).

        Returns
        -------
        float
            Estimated CPU cycles.
        """
        h, w = resolution
        return float(self._cpu_cycles_coeff * h * w)


# ---------------------------------------------------------------------------
# Faster R-CNN Detector
# ---------------------------------------------------------------------------


class FasterRCNNDetector(BaseDetector):
    """Faster R-CNN detector using torchvision.

    Falls back to mock detections if torchvision is unavailable.
    """

    _CYCLES_PER_PIXEL: float = 2500.0  # Heavier than YOLOv8

    def __init__(
        self,
        model_name: str = "faster_rcnn",
        confidence_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        super().__init__(model_name, confidence_threshold, device)
        self._model = None

    def load(self, weights_path: Optional[Path] = None) -> None:
        """Load Faster R-CNN ResNet-50 FPN from torchvision."""
        try:
            import torch
            import torchvision
            from torchvision.models.detection import (
                fasterrcnn_resnet50_fpn,
                FasterRCNN_ResNet50_FPN_Weights,
            )
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            self._model = fasterrcnn_resnet50_fpn(weights=weights)
            self._model.to(self.device)
            self._model.eval()
            self._is_loaded = True
            logger.info("FasterRCNNDetector loaded (ResNet50 FPN) | device=%s", self.device)
        except ImportError:
            logger.warning("torchvision not installed. FasterRCNNDetector will return mock detections.")
            self._is_loaded = True

    def detect(self, frame: np.ndarray, frame_id: int = 0) -> PerceptionLoad:
        """Run Faster R-CNN inference."""
        if not self._is_loaded:
            self.load()

        t_start = time.perf_counter()
        cpu_freq_mhz = psutil.cpu_freq()
        cpu_freq_hz = cpu_freq_mhz.current * 1e6 if cpu_freq_mhz else 2.0e9

        if self._model is None:
            t_ms = (time.perf_counter() - t_start) * 1000.0
            return PerceptionLoad(inference_time_ms=t_ms, cpu_cycles=cpu_freq_hz * t_ms / 1000.0,
                                  frame_id=frame_id)

        import torch
        from torchvision.transforms.functional import to_tensor
        frame_t = to_tensor(frame).unsqueeze(0).to(self.device)

        with torch.no_grad():
            predictions = self._model(frame_t)
        t_ms = (time.perf_counter() - t_start) * 1000.0
        cpu_cycles = cpu_freq_hz * t_ms / 1000.0

        detections: List[Detection] = []
        confidences: List[float] = []
        for pred in predictions:
            boxes  = pred["boxes"].cpu().numpy()
            scores = pred["scores"].cpu().numpy()
            labels = pred["labels"].cpu().numpy()
            for box, score, label in zip(boxes, scores, labels):
                if score >= self.confidence_threshold:
                    detections.append(Detection(
                        bbox=tuple(box.tolist()),
                        confidence=float(score),
                        class_id=int(label),
                    ))
                    confidences.append(float(score))

        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return PerceptionLoad(
            inference_time_ms=t_ms,
            cpu_cycles=cpu_cycles,
            num_detections=len(detections),
            mean_confidence=mean_conf,
            frame_id=frame_id,
            detections=detections,
        )

    def estimate_cpu_cycles(self, resolution: Tuple[int, int]) -> float:
        """Estimate CPU cycles for one inference using linear pixel model."""
        h, w = resolution
        return float(self._CYCLES_PER_PIXEL * h * w)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class DetectorFactory:
    """Factory that instantiates the correct detector backend by name."""

    _REGISTRY: Dict[str, type] = {
        "yolov8n": YOLOv8Detector,
        "yolov8s": YOLOv8Detector,
        "faster_rcnn": FasterRCNNDetector,
    }

    @classmethod
    def create(
        cls,
        model_name: str,
        confidence_threshold: float = 0.5,
        device: str = "cpu",
        **kwargs: Any,
    ) -> BaseDetector:
        if model_name not in cls._REGISTRY:
            raise ValueError(
                f"Unknown detector '{model_name}'. Available: {list(cls._REGISTRY.keys())}"
            )
        backend_cls = cls._REGISTRY[model_name]
        return backend_cls(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            device=device,
            **kwargs,
        )

    @classmethod
    def register(cls, name: str, backend: type) -> None:
        if not issubclass(backend, BaseDetector):
            raise TypeError("backend must be a subclass of BaseDetector.")
        cls._REGISTRY[name] = backend
        logger.info("Registered custom detector backend: '%s'.", name)
