"""Post-norm DETR attention blocks with position embeddings on queries and keys."""

from __future__ import annotations

from torch import Tensor, nn


class DETREncoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, feedforward_dim: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, feedforward_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(feedforward_dim, hidden_dim),
        )
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: Tensor, position: Tensor, padding_mask: Tensor) -> Tensor:
        positioned = features + position
        attended, _ = self.attention(
            positioned, positioned, features, key_padding_mask=padding_mask, need_weights=False,
        )
        features = self.attention_norm(features + self.dropout(attended))
        return self.feedforward_norm(features + self.dropout(self.feedforward(features)))


class DETRDecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, feedforward_dim: int, dropout: float):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout, batch_first=True,
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout, batch_first=True,
        )
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, feedforward_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(feedforward_dim, hidden_dim),
        )
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, queries: Tensor, query_position: Tensor, memory: Tensor, position: Tensor,
        padding_mask: Tensor,
    ) -> Tensor:
        positioned = queries + query_position
        attended, _ = self.self_attention(positioned, positioned, queries, need_weights=False)
        queries = self.self_norm(queries + self.dropout(attended))
        attended, _ = self.cross_attention(
            queries + query_position, memory + position, memory,
            key_padding_mask=padding_mask, need_weights=False,
        )
        queries = self.cross_norm(queries + self.dropout(attended))
        return self.feedforward_norm(queries + self.dropout(self.feedforward(queries)))
