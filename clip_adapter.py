from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
from torch import nn


@dataclass(frozen=True)
class AdapterConfig:
    input_dim: int
    bottleneck_dim: int
    alpha: float = 0.2
    learnable_alpha: bool = False
    adapter_type: Literal["mlp", "gated"] = "mlp"
    dropout: float = 0.0
    act: Literal["relu", "gelu"] = "relu"
    layernorm: bool = False
    zero_init: bool = True


class VisualAdapter(nn.Module):
    def __init__(self, config: AdapterConfig):
        super().__init__()
        self.config = config

        self.pre_ln = nn.LayerNorm(config.input_dim) if config.layernorm else nn.Identity()
        self.down = nn.Linear(config.input_dim, config.bottleneck_dim, bias=True)
        self.act = nn.ReLU(inplace=True) if config.act == "relu" else nn.GELU()
        self.drop = nn.Dropout(p=float(config.dropout)) if config.dropout and config.dropout > 0 else nn.Identity()
        self.up = nn.Linear(config.bottleneck_dim, config.input_dim, bias=True)

        if config.adapter_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(config.input_dim, max(1, config.bottleneck_dim // 4), bias=True),
                nn.ReLU(inplace=True),
                nn.Linear(max(1, config.bottleneck_dim // 4), 1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

        if config.learnable_alpha:
            self._alpha = nn.Parameter(torch.tensor(float(config.alpha)))
        else:
            self.register_buffer("_alpha", torch.tensor(float(config.alpha)), persistent=True)

        if config.zero_init:
            nn.init.zeros_(self.up.weight)
            if self.up.bias is not None:
                nn.init.zeros_(self.up.bias)

    @property
    def alpha(self) -> torch.Tensor:
        return self._alpha

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        x = self.pre_ln(image_features)
        adapted = self.up(self.drop(self.act(self.down(x))))

        a = self.alpha.to(dtype=image_features.dtype, device=image_features.device).clamp(0.0, 1.0)
        if self.gate is not None:
            gate = self.gate(x).to(dtype=image_features.dtype, device=image_features.device)
            a = a * gate

        return a * adapted + (1.0 - a) * image_features


def infer_image_feature_dim(clip_model) -> int:
    for attr in ("output_dim", "embed_dim"):
        if hasattr(clip_model, "visual") and hasattr(clip_model.visual, attr):
            return int(getattr(clip_model.visual, attr))
    raise RuntimeError("Unable to infer CLIP image feature dim; expected clip_model.visual.output_dim/embed_dim.")

