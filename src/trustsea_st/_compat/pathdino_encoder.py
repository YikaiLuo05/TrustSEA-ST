"""PathDINO encoder wrapper used by TrustSEA-ST.

This module intentionally keeps the official PathDino implementation external:
point ``pathdino_code_path`` to the official ``PathDino.py`` file or place that
file on ``PYTHONPATH``. The wrapper handles tensor preprocessing and chunked
feature extraction inside this repository.
"""

from __future__ import annotations

import importlib
import importlib.util
import contextlib
import io
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _load_pathdino_module(pathdino_code_path: Optional[str] = None):
    """Load the official PathDino.py module from a file/directory or PYTHONPATH."""
    if pathdino_code_path:
        code_path = Path(pathdino_code_path).expanduser()
        if code_path.is_dir():
            code_path = code_path / "PathDino.py"
        if not code_path.exists():
            raise FileNotFoundError(
                f"PathDino.py not found at {code_path}. "
                "Clone https://github.com/KimiaLabMayo/PathDino or pass --pathdino_code_path."
            )

        module_dir = str(code_path.parent.resolve())
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)

        spec = importlib.util.spec_from_file_location("pathdino_official", str(code_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import PathDino module from {code_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    try:
        return importlib.import_module("PathDino")
    except ImportError as exc:
        raise ImportError(
            "Could not import official PathDino.py. Pass --pathdino_code_path "
            "or put PathDino.py on PYTHONPATH."
        ) from exc


class PathDinoEncoder(nn.Module):
    """Frozen PathDino-512 feature extractor returning CLS embeddings [N, 384]."""

    def __init__(
        self,
        weights_path: str,
        code_path: Optional[str] = None,
        image_size: int = 512,
        trainable: bool = False,
        suppress_model_stdout: bool = True,
    ):
        super().__init__()
        self.output_dim = 384
        self.image_size = int(image_size)
        self.trainable = bool(trainable)
        self.suppress_model_stdout = bool(suppress_model_stdout)

        module = _load_pathdino_module(code_path)
        if not hasattr(module, "get_pathDino_model"):
            raise AttributeError("Official PathDino module does not expose get_pathDino_model().")

        weights = Path(weights_path).expanduser()
        if not weights.exists():
            raise FileNotFoundError(
                f"PathDino weights not found at {weights}. Expected PathDino512.pth."
            )

        model, _ = module.get_pathDino_model(weights_path=str(weights))
        self.model = model
        for param in self.model.parameters():
            param.requires_grad = self.trainable
        if not self.trainable:
            self.model.eval()

        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        logger.info(
            "PathDino encoder initialized: weights=%s, image_size=%d, trainable=%s",
            os.fspath(weights),
            self.image_size,
            self.trainable,
        )

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if x.detach().amax().item() > 2.0:
            x = x / 255.0
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return (x - self.imagenet_mean.to(x.device)) / self.imagenet_std.to(x.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            b, n, c, h, w = x.shape
            x = x.reshape(b * n, c, h, w)
            feat = self.forward(x)
            return feat.reshape(b, n, -1)
        if x.dim() != 4:
            raise ValueError(f"PathDino expects [N,C,H,W] or [B,N,C,H,W], got {tuple(x.shape)}")
        if not self.trainable:
            self.model.eval()
        x = self._preprocess(x)
        if self.suppress_model_stdout:
            with contextlib.redirect_stdout(io.StringIO()):
                return self.model(x)
        return self.model(x)

    def get_output_dim(self) -> int:
        return self.output_dim


def get_pathdino_encoder(
    weights_path: str = "checkpoints/PathDino512.pth",
    code_path: Optional[str] = None,
    image_size: int = 512,
    trainable: bool = False,
) -> PathDinoEncoder:
    return PathDinoEncoder(
        weights_path=weights_path,
        code_path=code_path,
        image_size=image_size,
        trainable=trainable,
    )
