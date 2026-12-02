"""Resumable batch sampler separating read-ahead from completed optimizer updates.

Distilled from the FCOS end-to-end reference pipeline: iterating never advances
the saved training cursor until the trainer explicitly calls
`mark_batch_complete()`, guaranteeing exact data order recovery on resume.
"""

from __future__ import annotations

from typing import Any, Iterator

import torch
from torch.utils.data import Sampler


class ResumableBatchSampler(Sampler[list[int]]):
    """Persistable batch permutation and cursor for iteration-based training."""

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        for name, value, minimum in (("dataset_size", dataset_size, 0), ("batch_size", batch_size, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
            raise ValueError("shuffle and drop_last must be booleans")
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._seed = seed
        self._pass_count = 0
        self._order: torch.Tensor | None = None
        self._next_batch = 0
        self._issued_batches = 0

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_size // self.batch_size
        return (self.dataset_size + self.batch_size - 1) // self.batch_size

    def _build_order(self) -> torch.Tensor:
        if not self.shuffle:
            return torch.arange(self.dataset_size, device="cpu", dtype=torch.int64)
        if self._seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(self._seed + self._pass_count)
            self._pass_count += 1
            return torch.randperm(self.dataset_size, generator=generator, device="cpu")
        self._pass_count += 1
        return torch.randperm(self.dataset_size, device="cpu")

    def __iter__(self) -> Iterator[list[int]]:
        if self._order is None or self._next_batch == len(self):
            self._order = self._build_order()
            self._next_batch = 0
            self._issued_batches = 0
        for batch_index in range(self._next_batch, len(self)):
            start = batch_index * self.batch_size
            self._issued_batches = max(self._issued_batches, batch_index + 1)
            yield self._order[start : start + self.batch_size].tolist()

    def mark_batch_complete(self) -> None:
        """Commit one yielded batch after its training step completes (or AMP overflow skips)."""
        if self._next_batch >= self._issued_batches:
            raise ValueError("no yielded, unfinished batch is available to complete")
        self._next_batch += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "order": None if self._order is None else self._order.clone(),
            "next_batch": self._next_batch,
            "pass_count": self._pass_count,
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        required = {"order", "next_batch", "dataset_size", "batch_size", "shuffle", "drop_last"}
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError("incomplete batch sampler state")
        for name in ("dataset_size", "batch_size", "shuffle", "drop_last"):
            value = state[name]
            expected = getattr(self, name)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"saved sampler {name} does not match the current loader")
        cursor = state["next_batch"]
        if isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor <= len(self):
            raise ValueError("next_batch must be an integer within the current pass")
        order = state["order"]
        if order is None:
            if cursor != 0:
                raise ValueError("an uninitialized order must have next_batch=0")
        else:
            if (
                not isinstance(order, torch.Tensor)
                or order.dtype != torch.int64
                or order.ndim != 1
                or order.numel() != self.dataset_size
            ):
                raise ValueError("order must be a one-dimensional int64 index permutation")
            order = order.detach().to(device="cpu").clone()
            if not torch.equal(order.sort().values, torch.arange(self.dataset_size, device="cpu")):
                raise ValueError("order must contain every dataset index exactly once")
        self._order = order
        self._next_batch = cursor
        self._issued_batches = cursor
        self._pass_count = int(state.get("pass_count", self._pass_count))
