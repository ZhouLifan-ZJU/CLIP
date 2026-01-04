from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass(frozen=True)
class AdapterConfig:
    input_dim: int
    bottleneck_dim: int
    alpha: float = 0.2
    learnable_alpha: bool = False


class VisualAdapter(nn.Module):
    def __init__(self, config: AdapterConfig):
        super().__init__()
        self.config = config
        self.down = nn.Linear(config.input_dim, config.bottleneck_dim, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.up = nn.Linear(config.bottleneck_dim, config.input_dim, bias=False)

        if config.learnable_alpha:
            self._alpha = nn.Parameter(torch.tensor(float(config.alpha)))
        else:
            self.register_buffer("_alpha", torch.tensor(float(config.alpha)), persistent=True)

    @property
    def alpha(self) -> torch.Tensor:
        return self._alpha

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        adapted = self.up(self.act(self.down(image_features)))
        a = self.alpha.to(dtype=image_features.dtype, device=image_features.device).clamp(0.0, 1.0)
        return a * adapted + (1.0 - a) * image_features


def infer_image_feature_dim(clip_model) -> int:
    for attr in ("output_dim", "embed_dim"):
        if hasattr(clip_model, "visual") and hasattr(clip_model.visual, attr):
            return int(getattr(clip_model.visual, attr))
    raise RuntimeError("Unable to infer CLIP image feature dim; expected clip_model.visual.output_dim/embed_dim.")

