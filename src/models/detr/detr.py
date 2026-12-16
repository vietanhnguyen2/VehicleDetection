"""Single-scale ResNet-50 DETR as described by Carion et al. (2020)."""

from __future__ import annotations

import math
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.backbones.resnet50 import ResNet50
from src.models.detr.transformer import DETRDecoderLayer, DETREncoderLayer


class DETRPrediction(TypedDict):
    logits: Tensor
    boxes: Tensor


def sine_position_embedding(valid_pixels: Tensor, hidden_dim: int) -> Tensor:
    """Return 2-D position encodings in [B, H, W, D] for the valid feature grid."""
    row = valid_pixels.cumsum(dim=1, dtype=torch.float32)
    col = valid_pixels.cumsum(dim=2, dtype=torch.float32)
    row = 2 * math.pi * row / (row[:, -1:, :] + 1e-6)
    col = 2 * math.pi * col / (col[:, :, -1:] + 1e-6)
    channels_per_axis = hidden_dim // 2
    bands = torch.arange(0, channels_per_axis, 2, device=valid_pixels.device)
    frequency = 10_000 ** (bands.float() / channels_per_axis)
    row = row[..., None] / frequency
    col = col[..., None] / frequency
    row_encoding = torch.stack((row.sin(), row.cos()), dim=-1).flatten(-2)
    col_encoding = torch.stack((col.sin(), col.cos()), dim=-1).flatten(-2)
    return torch.cat((row_encoding, col_encoding), dim=-1)


class DETR(nn.Module):
    """Return class logits and normalized cxcywh boxes for learned object queries."""

    def __init__(
        self,
        num_classes: int,
        *,
        pretrained_backbone: bool = False,
        trainable_backbone_layers: int = 3,
        dilate_last_stage: bool = False,
        num_queries: int = 100,
        hidden_dim: int = 256,
        num_heads: int = 8,
        encoder_layers: int = 6,
        decoder_layers: int = 6,
        feedforward_dim: int = 2048,
        dropout: float = 0.1,
        aux_loss: bool = True,
    ) -> None:
        super().__init__()
        if min(num_classes, num_queries, encoder_layers, decoder_layers, feedforward_dim) <= 0:
            raise ValueError("DETR class, query and layer counts and feedforward_dim must be positive")
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % 4 or hidden_dim % num_heads:
            raise ValueError("DETR hidden_dim must be divisible by four and by num_heads")

        self.hidden_dim = hidden_dim
        self.aux_loss = aux_loss
        self.backbone = ResNet50(
            pretrained=pretrained_backbone, dilate_last_stage=dilate_last_stage,
        )
        stages = ("layer4", "layer3", "layer2", "layer1", "conv1")
        for name in stages[trainable_backbone_layers:]:
            getattr(self.backbone, name).requires_grad_(False)
        for layer in self.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.requires_grad_(False)
        self.input_projection = nn.Conv2d(2048, hidden_dim, kernel_size=1)
        self.queries = nn.Embedding(num_queries, hidden_dim)
        self.encoder = nn.ModuleList(
            DETREncoderLayer(hidden_dim, num_heads, feedforward_dim, dropout)
            for _ in range(encoder_layers)
        )
        self.decoder = nn.ModuleList(
            DETRDecoderLayer(hidden_dim, num_heads, feedforward_dim, dropout)
            for _ in range(decoder_layers)
        )
        for stack in (self.encoder, self.decoder):
            for parameter in stack.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.box_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 4),
        )
        self.train()

    def train(self, mode: bool = True) -> DETR:
        super().train(mode)
        for layer in self.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def _predict(self, queries: Tensor) -> DETRPrediction:
        queries = self.decoder_norm(queries)
        return {"logits": self.class_head(queries), "boxes": self.box_head(queries).sigmoid()}

    def forward(
        self, images: Tensor, pixel_mask: Tensor,
    ) -> tuple[DETRPrediction, list[DETRPrediction]]:
        features = self.input_projection(self.backbone(images)["c5"])
        valid_pixels = F.interpolate(
            pixel_mask[:, None].float(), size=features.shape[-2:], mode="nearest",
        )[:, 0].bool()
        padding_mask = ~valid_pixels.flatten(1)
        position = sine_position_embedding(valid_pixels, self.hidden_dim).flatten(1, 2)
        position = position.to(dtype=features.dtype)
        memory = features.flatten(2).transpose(1, 2)
        for layer in self.encoder:
            memory = layer(memory, position, padding_mask)

        query_position = self.queries.weight.to(dtype=memory.dtype).expand(len(images), -1, -1)
        queries = torch.zeros_like(query_position)
        auxiliary = []
        for index, layer in enumerate(self.decoder):
            queries = layer(queries, query_position, memory, position, padding_mask)
            if self.training and self.aux_loss and index < len(self.decoder) - 1:
                auxiliary.append(self._predict(queries))
        return self._predict(queries), auxiliary
