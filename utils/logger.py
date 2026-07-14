"""
utils/logger.py
================
Centralised Logging Configuration.

Overview
--------
Provides functions to configure consistent logging formats across the training,
adaptation, and evaluation scripts. It directs outputs to:
  - The system console (standard out).
  - Text files in `outputs/logs/run.log` (for persistent traceback reviews).

Example Usage
-------------
>>> from utils.logger import setup_logging
>>> setup_logging(level="INFO", log_file="outputs/logs/train.log")
>>> import logging
>>> logger = logging.getLogger(__name__)
>>> logger.info("Logger system configured successfully.")
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    console_output: bool = True,
) -> None:
    """Initialise global logging setups.

    Parameters
    ----------
    level : str
        Global minimum logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR').
    log_file : Optional[Path]
        Target file path for logging file handler. If directories do not exist, they are created.
    console_output : bool
        If True, log outputs to stdout.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level}")

    handlers = []

    # Console Handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] (%(name)s:%(lineno)d) - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(console_formatter)
        handlers.append(console_handler)

    # File Handler
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] (%(name)s:%(lineno)d) - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_formatter)
        handlers.append(file_handler)

    # Root Logger Setup
    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=True,  # Overwrites existing config to enforce formats
    )

    logger = logging.getLogger(__name__)
    logger.info("Logging configured. Level=%s | Log File=%s", level, log_file)
