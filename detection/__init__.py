"""Perception-aware object detection and CPU calibration modules."""

from detection.detector import (
    BaseDetector,
    Detection,
    DetectorFactory,
    FasterRCNNDetector,
    PerceptionLoad,
    YOLOv8Detector,
)
from detection.calibration import (
    CalibrationDatabase,
    CalibrationResult,
    CPUCycleRegressor,
    InferenceProfiler,
    ProfileRecord,
)
from detection.dataset_loader import (
    AnnotatedFrame,
    BaseDatasetLoader,
    DatasetLoaderFactory,
    UAVDTLoader,
    VisDroneLoader,
)
from detection.preprocess import (
    BasePreprocessor,
    DatasetStatistics,
    PreprocessConfig,
    UAVDTPreprocessor,
    VisDronePreprocessor,
)

__all__ = [
    "BaseDetector",
    "Detection",
    "DetectorFactory",
    "FasterRCNNDetector",
    "PerceptionLoad",
    "YOLOv8Detector",
    "CalibrationDatabase",
    "CalibrationResult",
    "CPUCycleRegressor",
    "InferenceProfiler",
    "ProfileRecord",
    "AnnotatedFrame",
    "BaseDatasetLoader",
    "DatasetLoaderFactory",
    "UAVDTLoader",
    "VisDroneLoader",
    "BasePreprocessor",
    "DatasetStatistics",
    "PreprocessConfig",
    "UAVDTPreprocessor",
    "VisDronePreprocessor",
]
