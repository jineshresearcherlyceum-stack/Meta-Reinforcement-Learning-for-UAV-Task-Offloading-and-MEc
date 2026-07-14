"""
utils/config_loader.py
======================
Load and merge YAML configuration files with includes support.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml


def _coerce_scalar(value: Any) -> Any:
    """Convert YAML string numerics (e.g. '2.0e9') to int/float when safe."""
    if not isinstance(value, str):
        return value

    stripped = value.strip()
    if not stripped:
        return value

    lower = stripped.lower()
    if lower in {"true", "false"}:
        return lower == "true"

    try:
        if any(ch in stripped for ch in (".", "e", "E")):
            return float(stripped)
        return int(stripped)
    except ValueError:
        return value


def _coerce_numeric_types(value: Any) -> Any:
    """Recursively coerce string-encoded numeric YAML values."""
    if isinstance(value, dict):
        return {key: _coerce_numeric_types(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_coerce_numeric_types(item) for item in value]
    return _coerce_scalar(value)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: Path) -> Dict[str, Any]:
    """
    Load master config and merge all included sub-configs.

    Parameters
    ----------
    config_path : Path
        Path to master config.yaml.

    Returns
    -------
    Dict[str, Any]
        Fully merged configuration dictionary.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = yaml.safe_load(f) or {}

    base_dir = config_path.parent
    includes: List[str] = config.pop("includes", [])

    merged: Dict[str, Any] = {}
    for include_file in includes:
        include_path = base_dir / include_file
        if not include_path.exists():
            raise FileNotFoundError(f"Included config not found: {include_path}")
        with open(include_path, "r", encoding="utf-8") as f:
            sub_cfg = yaml.safe_load(f) or {}
        merged = _deep_merge(merged, sub_cfg)

    merged = _deep_merge(merged, config)
    return _coerce_numeric_types(merged)
