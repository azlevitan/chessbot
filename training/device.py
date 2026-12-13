"""Select the training device and release cached MPS memory."""

from __future__ import annotations

import torch


def default_device() -> torch.device:
    """Apple-GPU `mps` when available, else `cpu`."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def empty_cache(device: torch.device) -> None:
    """Release cached MPS memory. Call at the end of every training epoch."""
    if device.type == "mps":
        torch.mps.empty_cache()
