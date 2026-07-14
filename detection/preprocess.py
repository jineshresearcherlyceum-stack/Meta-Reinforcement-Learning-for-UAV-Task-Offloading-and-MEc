"""
detection/preprocess.py
========================
Offline preprocessing pipeline for VisDrone and UAVDT datasets.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PreprocessConfig:
    """Configuration for the preprocessing pipeline."""

    target_resolution: Tuple[int, int] = (640, 640)
    normalise_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalise_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    augment: bool = False
    cache_dir: Path = Path("datasets/processed")
    overwrite_cache: bool = False
    num_workers: int = 4


class BasePreprocessor(ABC):
    """Abstract interface for dataset preprocessors."""

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config
        logger.info(
            "Initialised %s | resolution=%s",
            self.__class__.__name__,
            config.target_resolution,
        )

    @abstractmethod
    def preprocess_frame(
        self, image_path: Path, annotations: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        ...

    @abstractmethod
    def run(self, dataset_root: Path, split: str = "train") -> None:
        ...


def _letterbox_resize(
    image: np.ndarray,
    target_hw: Tuple[int, int],
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize image with aspect-ratio preservation and padding."""
    target_h, target_w = target_hw
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    try:
        from PIL import Image
        pil_img = Image.fromarray(image.astype(np.uint8))
        resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (target_w, target_h), (114, 114, 114))
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
        output = np.asarray(canvas, dtype=np.float32) / 255.0
    except ImportError:
        output = np.zeros((target_h, target_w, 3), dtype=np.float32)

    return output, scale, (pad_x if "pad_x" in locals() else 0, pad_y if "pad_y" in locals() else 0)


def _normalise_chw(
    image_hwc: np.ndarray,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> np.ndarray:
    """Convert HWC float image to normalised CHW tensor."""
    chw = np.transpose(image_hwc, (2, 0, 1)).astype(np.float32)
    mean_arr = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.array(std, dtype=np.float32).reshape(3, 1, 1)
    return (chw - mean_arr) / std_arr


def _adjust_bbox_xywh(
    bbox: Tuple[float, float, float, float],
    scale: float,
    pad: Tuple[int, int],
) -> Tuple[float, float, float, float]:
    """Adjust VisDrone-style bbox after letterbox resize."""
    x, y, w, h = bbox
    x = x * scale + pad[0]
    y = y * scale + pad[1]
    w = w * scale
    h = h * scale
    return (float(x), float(y), float(w), float(h))


class VisDronePreprocessor(BasePreprocessor):
    """Preprocessor for the VisDrone dataset."""

    def preprocess_frame(
        self, image_path: Path, annotations: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        if image_path.exists():
            try:
                from PIL import Image
                image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
            except Exception:
                image = np.zeros((*self.config.target_resolution, 3), dtype=np.float32)
        else:
            image = np.zeros((480, 640, 3), dtype=np.float32)

        resized, scale, pad = _letterbox_resize(image, self.config.target_resolution)
        processed = _normalise_chw(resized, self.config.normalise_mean, self.config.normalise_std)

        processed_anns: List[Dict[str, Any]] = []
        for ann in annotations:
            bbox = ann.get("bbox", (0.0, 0.0, 0.0, 0.0))
            if len(bbox) == 4:
                x, y, w, h = _adjust_bbox_xywh(tuple(bbox), scale, pad)
                processed_anns.append({**ann, "bbox": (x, y, x + w, y + h)})
            else:
                processed_anns.append(dict(ann))

        return processed, processed_anns

    def run(self, dataset_root: Path, split: str = "train") -> None:
        from detection.dataset_loader import VisDroneLoader

        loader = VisDroneLoader(root_dir=dataset_root, split=split)
        loader.load()
        out_dir = self.config.cache_dir / "visdrone" / split
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest: List[Dict[str, Any]] = []
        for idx, frame in enumerate(loader):
            image, anns = self.preprocess_frame(frame.image_path, frame.annotations)
            cache_file = out_dir / f"{frame.frame_id}.npy"
            if self.config.overwrite_cache or not cache_file.exists():
                np.save(cache_file, image)
            manifest.append(
                {
                    "frame_id": frame.frame_id,
                    "cache_file": str(cache_file),
                    "num_annotations": len(anns),
                }
            )

        manifest_path = out_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.info("VisDrone preprocessing complete | frames=%d | out=%s", len(manifest), out_dir)


class UAVDTPreprocessor(BasePreprocessor):
    """Preprocessor for the UAVDT dataset."""

    def preprocess_frame(
        self, image_path: Path, annotations: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        return VisDronePreprocessor(self.config).preprocess_frame(image_path, annotations)

    def run(self, dataset_root: Path, split: str = "train") -> None:
        from detection.dataset_loader import UAVDTLoader

        loader = UAVDTLoader(root_dir=dataset_root, split=split)
        loader.load()
        out_dir = self.config.cache_dir / "uavdt" / split
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest: List[Dict[str, Any]] = []
        for frame in loader:
            image, anns = self.preprocess_frame(frame.image_path, frame.annotations)
            cache_file = out_dir / f"{frame.frame_id}.npy"
            if self.config.overwrite_cache or not cache_file.exists():
                np.save(cache_file, image)
            manifest.append(
                {
                    "frame_id": frame.frame_id,
                    "cache_file": str(cache_file),
                    "num_annotations": len(anns),
                }
            )

        manifest_path = out_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.info("UAVDT preprocessing complete | frames=%d | out=%s", len(manifest), out_dir)


@dataclass
class DatasetStatistics:
    """Utility to compute and persist dataset-level statistics."""

    mean: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    std: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    class_counts: Dict[str, int] = field(default_factory=dict)
    num_images: int = 0

    def compute(self, cache_dir: Path) -> Dict[str, Any]:
        """Compute statistics from cached preprocessed images."""
        cache_dir = Path(cache_dir)
        npy_files = list(cache_dir.rglob("*.npy"))
        if not npy_files:
            logger.warning("No cached .npy files found under %s", cache_dir)
            return {
                "mean": self.mean,
                "std": self.std,
                "class_counts": self.class_counts,
                "num_images": 0,
            }

        channel_sums = np.zeros(3, dtype=np.float64)
        channel_sq_sums = np.zeros(3, dtype=np.float64)
        pixel_count = 0

        for npy_path in npy_files:
            arr = np.load(npy_path)
            if arr.ndim == 3 and arr.shape[0] == 3:
                chw = arr.astype(np.float64)
            else:
                continue
            channel_sums += chw.reshape(3, -1).sum(axis=1)
            channel_sq_sums += (chw.reshape(3, -1) ** 2).sum(axis=1)
            pixel_count += chw.shape[1] * chw.shape[2]

        if pixel_count > 0:
            self.mean = (channel_sums / pixel_count).tolist()
            variance = channel_sq_sums / pixel_count - np.array(self.mean) ** 2
            self.std = np.sqrt(np.clip(variance, 1e-12, None)).tolist()
        self.num_images = len(npy_files)

        return {
            "mean": self.mean,
            "std": self.std,
            "class_counts": self.class_counts,
            "num_images": self.num_images,
        }

    def save(self, path: Path) -> None:
        """Persist computed statistics to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mean": self.mean,
                    "std": self.std,
                    "class_counts": self.class_counts,
                    "num_images": self.num_images,
                },
                f,
                indent=2,
            )
        logger.info("Dataset statistics saved to %s", path)

    @classmethod
    def load(cls, path: Path) -> "DatasetStatistics":
        """Load previously computed statistics from disk."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            mean=payload.get("mean", [0.0, 0.0, 0.0]),
            std=payload.get("std", [1.0, 1.0, 1.0]),
            class_counts=payload.get("class_counts", {}),
            num_images=int(payload.get("num_images", 0)),
        )
