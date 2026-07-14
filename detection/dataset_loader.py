"""
detection/dataset_loader.py
============================
Dataset loader module for aerial object detection datasets.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AnnotatedFrame:
    """Container for a single annotated aerial frame."""

    def __init__(
        self,
        frame_id: str,
        image_path: Path,
        annotations: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.frame_id = frame_id
        self.image_path = image_path
        self.annotations = annotations
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return (
            f"AnnotatedFrame(id={self.frame_id!r}, "
            f"n_annotations={len(self.annotations)})"
        )


class BaseDatasetLoader(ABC):
    """Abstract interface for aerial detection dataset loaders."""

    DATASET_NAME: str = "BaseDataset"

    def __init__(
        self,
        root_dir: Path,
        split: str = "train",
        class_filter: Optional[List[int]] = None,
        transform: Optional[Any] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.class_filter = class_filter
        self.transform = transform
        self._frames: List[AnnotatedFrame] = []
        logger.info(
            "Initialised %s loader | split=%s | root=%s",
            self.DATASET_NAME,
            split,
            root_dir,
        )

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def get_class_names(self) -> List[str]:
        ...

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[AnnotatedFrame]:
        return iter(self._frames)

    def __getitem__(self, idx: int) -> AnnotatedFrame:
        if not self._frames:
            raise RuntimeError(
                f"{self.DATASET_NAME}: call .load() before accessing items."
            )
        return self._frames[idx]

    def is_loaded(self) -> bool:
        return len(self._frames) > 0

    def summary(self) -> Dict[str, Any]:
        return {
            "dataset": self.DATASET_NAME,
            "split": self.split,
            "num_frames": len(self._frames),
            "num_annotations": sum(len(f.annotations) for f in self._frames),
        }


def _parse_visdrone_annotation_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse one VisDrone annotation row."""
    parts = line.strip().split(",")
    if len(parts) < 8:
        return None

    bbox_left = float(parts[0])
    bbox_top = float(parts[1])
    bbox_width = float(parts[2])
    bbox_height = float(parts[3])
    score = int(parts[4])
    category = int(parts[5])
    truncation = int(parts[6])
    occlusion = int(parts[7])

    if category <= 0 or score == 0:
        return None

    return {
        "bbox": (bbox_left, bbox_top, bbox_width, bbox_height),
        "class_id": category,
        "class_name": f"class_{category}",
        "truncation": truncation,
        "occlusion": occlusion,
        "score": score,
    }


def _create_synthetic_frames(
    dataset_name: str,
    split: str,
    class_names: List[str],
    num_frames: int = 32,
) -> List[AnnotatedFrame]:
    """Generate synthetic annotated frames when raw datasets are unavailable."""
    rng = np.random.default_rng(42)
    frames: List[AnnotatedFrame] = []
    for idx in range(num_frames):
        num_objs = int(rng.integers(1, 6))
        annotations = []
        for obj_idx in range(num_objs):
            class_id = int(rng.integers(1, len(class_names)))
            x = float(rng.uniform(0, 500))
            y = float(rng.uniform(0, 400))
            w = float(rng.uniform(20, 120))
            h = float(rng.uniform(20, 120))
            annotations.append(
                {
                    "bbox": (x, y, w, h),
                    "class_id": class_id,
                    "class_name": class_names[class_id] if class_id < len(class_names) else "object",
                    "truncation": 0,
                    "occlusion": 0,
                    "score": 1,
                }
            )
        frame_id = f"{dataset_name}_{split}_{idx:05d}"
        frames.append(
            AnnotatedFrame(
                frame_id=frame_id,
                image_path=Path(f"synthetic/{frame_id}.jpg"),
                annotations=annotations,
                metadata={"synthetic": True, "split": split},
            )
        )
    return frames


class VisDroneLoader(BaseDatasetLoader):
    """Loader for the VisDrone-DET2019 dataset."""

    DATASET_NAME = "VisDrone"
    CLASS_NAMES = [
        "ignored", "pedestrian", "people", "bicycle", "car",
        "van", "truck", "tricycle", "awning-tricycle", "bus",
        "motor", "others",
    ]

    SPLIT_DIRS = {
        "train": "VisDrone2019-DET-train",
        "val": "VisDrone2019-DET-val",
        "test": "VisDrone2019-DET-test-dev",
    }

    def load(self) -> None:
        """Parse VisDrone annotation files and populate self._frames."""
        self._frames = []
        split_dir_name = self.SPLIT_DIRS.get(self.split, self.SPLIT_DIRS["train"])
        split_dir = self.root_dir / split_dir_name
        images_dir = split_dir / "images"
        ann_dir = split_dir / "annotations"

        if not images_dir.exists() or not ann_dir.exists():
            logger.warning(
                "VisDrone dataset not found at %s. Using synthetic fallback frames.",
                split_dir,
            )
            self._frames = _create_synthetic_frames(
                self.DATASET_NAME, self.split, self.CLASS_NAMES
            )
            return

        for ann_path in sorted(ann_dir.glob("*.txt")):
            image_path = images_dir / f"{ann_path.stem}.jpg"
            annotations: List[Dict[str, Any]] = []
            with open(ann_path, "r", encoding="utf-8") as f:
                for line in f:
                    parsed = _parse_visdrone_annotation_line(line)
                    if parsed is None:
                        continue
                    if self.class_filter and parsed["class_id"] not in self.class_filter:
                        continue
                    parsed["class_name"] = (
                        self.CLASS_NAMES[parsed["class_id"]]
                        if parsed["class_id"] < len(self.CLASS_NAMES)
                        else "unknown"
                    )
                    annotations.append(parsed)

            self._frames.append(
                AnnotatedFrame(
                    frame_id=ann_path.stem,
                    image_path=image_path,
                    annotations=annotations,
                    metadata={"split": self.split},
                )
            )

        logger.info("VisDroneLoader loaded %d frames from %s", len(self._frames), split_dir)

    def get_class_names(self) -> List[str]:
        return self.CLASS_NAMES


class UAVDTLoader(BaseDatasetLoader):
    """Loader for the UAVDT dataset."""

    DATASET_NAME = "UAVDT"
    CLASS_NAMES = ["car", "truck", "bus"]

    def load(self) -> None:
        """Parse UAVDT annotation files and populate self._frames."""
        self._frames = []
        benchmark_dir = self.root_dir / "UAV-benchmark-M"

        if not benchmark_dir.exists():
            logger.warning(
                "UAVDT dataset not found at %s. Using synthetic fallback frames.",
                benchmark_dir,
            )
            self._frames = _create_synthetic_frames(
                self.DATASET_NAME, self.split, self.CLASS_NAMES
            )
            return

        for seq_dir in sorted(benchmark_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            gt_dir = seq_dir / "GT"
            if not gt_dir.exists():
                continue

            for ann_path in sorted(gt_dir.glob("*.txt")):
                image_path = seq_dir / f"{ann_path.stem}.jpg"
                annotations: List[Dict[str, Any]] = []
                with open(ann_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parsed = _parse_visdrone_annotation_line(line)
                        if parsed is None:
                            continue
                        if self.class_filter and parsed["class_id"] not in self.class_filter:
                            continue
                        class_id = min(parsed["class_id"], len(self.CLASS_NAMES) - 1)
                        parsed["class_id"] = class_id
                        parsed["class_name"] = self.CLASS_NAMES[class_id]
                        annotations.append(parsed)

                self._frames.append(
                    AnnotatedFrame(
                        frame_id=f"{seq_dir.name}_{ann_path.stem}",
                        image_path=image_path,
                        annotations=annotations,
                        metadata={"sequence": seq_dir.name, "split": self.split},
                    )
                )

        if not self._frames:
            self._frames = _create_synthetic_frames(
                self.DATASET_NAME, self.split, self.CLASS_NAMES
            )

        logger.info("UAVDTLoader loaded %d frames from %s", len(self._frames), benchmark_dir)

    def get_class_names(self) -> List[str]:
        return self.CLASS_NAMES


class DatasetLoaderFactory:
    """Factory to instantiate dataset loaders by name."""

    _REGISTRY: Dict[str, type] = {
        "visdrone": VisDroneLoader,
        "uavdt": UAVDTLoader,
    }

    @classmethod
    def create(
        cls,
        name: str,
        root_dir: Path,
        split: str = "train",
        **kwargs: Any,
    ) -> BaseDatasetLoader:
        if name not in cls._REGISTRY:
            raise ValueError(
                f"Unknown dataset '{name}'. Available: {list(cls._REGISTRY.keys())}"
            )
        return cls._REGISTRY[name](root_dir=root_dir, split=split, **kwargs)
