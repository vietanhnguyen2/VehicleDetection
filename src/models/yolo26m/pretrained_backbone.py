"""Import only layers 0–10 from the official YOLO26m detection checkpoint."""

import hashlib
import logging
from pathlib import Path

from torch import nn

LOGGER = logging.getLogger(__name__)
CHECKPOINT_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt"
CHECKPOINT_SHA256 = "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"

# The official model uses a flat list. The local model groups the same layers by stage.
_BACKBONE_LAYERS = (
    "stem.0",
    "stem.1",
    "stem.2",
    "stage3.0",
    "stage3.1",
    "stage4.0",
    "stage4.1",
    "stage5.0",
    "stage5.1",
    "stage5.2",
    "stage5.3",
)


def load_pretrained_backbone(backbone: nn.Module, weights: str | Path) -> None:
    """Copy weights and BatchNorm buffers while keeping local parameters trainable."""
    path = Path(weights).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing YOLO26m backbone checkpoint {path}. Download {CHECKPOINT_URL} "
            "and set model.weights to its local path."
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f"YOLO26m SHA-256 mismatch for {path}. Use {CHECKPOINT_URL}")

    from ultralytics.nn.tasks import torch_safe_load

    checkpoint, _ = torch_safe_load(str(path.resolve()), safe_only=True)
    layers = checkpoint["model"].model
    names = {"m": "blocks", "attn": "attention", "ffn": "feed_forward"}
    state = {}
    for index, local_name in enumerate(_BACKBONE_LAYERS):
        for key, value in layers[index].state_dict().items():
            # Translate C3k2/C3k/C2PSA repeats and the two PSA submodules.
            suffix = ".".join(names.get(part, part) for part in key.split("."))
            state[f"{local_name}.{suffix}"] = value

    backbone.load_state_dict(state, strict=True)
    LOGGER.info(
        "Loaded %d YOLO26m backbone tensors from %s (sha256=%s)",
        len(state),
        path,
        CHECKPOINT_SHA256,
    )
