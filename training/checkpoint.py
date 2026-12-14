"""Save / load `ChessNet` checkpoints (`.pt`)."""

from __future__ import annotations

from pathlib import Path

import torch

from models.net import ChessNet, ResBlock

ARCH = "se-resnet-6x64"
DEPTHS = {ARCH: 6, "se-resnet-8x64": 8}


def deepen(model: ChessNet) -> None:
    """Append identity blocks to an eval-mode 6x64 network on CPU."""
    if len(model.trunk) != 6:
        raise ValueError("depth trial requires a six-block incumbent")
    for _ in range(2):
        block = ResBlock()
        # The incoming trunk activations already passed through ReLU.
        torch.nn.init.zeros_(block.conv2[1].weight)
        torch.nn.init.zeros_(block.conv2[1].bias)
        model.trunk.append(block.eval())


def save_checkpoint(model: ChessNet, path: str | Path) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": f"se-resnet-{len(model.trunk)}x64", "model_state": state}, Path(path))


def load_checkpoint(path: str | Path) -> ChessNet:
    """Load a checkpoint onto the CPU in eval mode."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ckpt.get("arch") not in DEPTHS:
        raise ValueError(f"{path}: unexpected arch {ckpt.get('arch')!r}, want one of {list(DEPTHS)}")
    model = ChessNet(DEPTHS[ckpt["arch"]])
    model.load_state_dict(ckpt["model_state"])
    return model.eval()
