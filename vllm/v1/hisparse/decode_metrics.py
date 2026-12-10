# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Asynchronous decode Top-K hit counts for the HiSparse connector."""

from collections import deque
from collections.abc import Sequence

import torch

DecodeTopKSample = tuple[str, str, int, int]


class DecodeTopKMetrics:
    """Count per layer and input-batch request row on the model stream."""

    def __init__(
        self, layer_names: Sequence[str], max_num_reqs: int, device: torch.device
    ) -> None:
        self.layer_names = tuple(layer_names)
        self.counts = torch.zeros(
            (len(layer_names), max_num_reqs, 2), dtype=torch.int32, device=device
        )
        self._pending: deque[tuple[torch.Event, torch.Tensor, tuple[str, ...]]] = (
            deque()
        )
        self._available: list[tuple[torch.Event, torch.Tensor]] = []
        self.request_ids: tuple[str, ...] = ()

    def start(self, request_ids: Sequence[str]) -> None:
        self.request_ids = tuple(request_ids)
        self.counts.zero_()

    def record(
        self,
        layer: int,
        request_rows: torch.Tensor,
        hits: torch.Tensor,
        misses: torch.Tensor,
    ) -> None:
        rows = request_rows.to(torch.int64)
        # The graph reads mutable request metadata. Mask padded or invalid
        # rows before indexing, and never consult the Python request list here.
        limit = self.counts.shape[1]
        valid = (rows >= 0) & (rows < limit)
        deltas = torch.stack(
            (hits.sum(dim=1, dtype=torch.int32), misses.sum(dim=1, dtype=torch.int32)),
            dim=1,
        )
        self.counts[layer].index_add_(
            0, rows.clamp(0, limit - 1), deltas.masked_fill(~valid[:, None], 0)
        )

    def snapshot(self) -> None:
        if not self.request_ids:
            return
        if self._available:
            event, host = self._available.pop()
        else:
            event = torch.Event()
            host = torch.empty_like(self.counts, device="cpu", pin_memory=True)
        host.copy_(self.counts, non_blocking=True)
        event.record()
        self._pending.append((event, host, self.request_ids))
        self.request_ids = ()

    def drain(self) -> list[DecodeTopKSample]:
        samples: list[DecodeTopKSample] = []
        while self._pending and self._pending[0][0].query():
            event, host, request_ids = self._pending.popleft()
            for layer, counts in zip(self.layer_names, host.tolist(), strict=True):
                for request_id, (hits, misses) in zip(request_ids, counts):
                    if hits or misses:
                        samples.append((layer, request_id, hits, misses))
            self._available.append((event, host))
        return samples
