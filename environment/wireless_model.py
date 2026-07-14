"""
environment/wireless_model.py
==============================
Alias module for the air-to-ground wireless channel model.

The manuscript wireless communication model is implemented in channel_model.py.
This module re-exports the same classes for compatibility with the project layout.
"""

from environment.channel_model import (
    ChannelModel,
    ChannelState,
    FadingModel,
    LoSProbabilityModel,
    PathLossModel,
)

__all__ = [
    "ChannelModel",
    "ChannelState",
    "FadingModel",
    "LoSProbabilityModel",
    "PathLossModel",
]
