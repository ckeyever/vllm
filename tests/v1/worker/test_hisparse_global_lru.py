# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from random import Random

import pytest
import torch

from vllm.v1.hisparse.global_lru import plan_global_hot


@dataclass(frozen=True)
class SourceRow:
    """Identity of a committed Host KV row on one worker."""

    layer: int
    page: int
    generation: int
    row: int = 0


@dataclass(frozen=True)
class ReadPlan:
    slots: tuple[int, ...]
    misses: tuple[tuple[SourceRow, int], ...]
    protected: frozenset[SourceRow]


class GlobalLRUReference:
    """CPU oracle for slot assignment with fills consumed in plan order."""

    def __init__(self, capacity: int):
        self.free = deque(range(capacity))
        self.cached: OrderedDict[SourceRow, int] = OrderedDict()
        self.readers: Counter[SourceRow] = Counter()

    def plan(self, selected: list[SourceRow]) -> ReadPlan:
        unique = dict.fromkeys(selected)
        missing = [row for row in unique if row not in self.cached]
        evictable = (
            row for row in self.cached if row not in unique and row not in self.readers
        )
        needed = max(len(missing) - len(self.free), 0)
        victims = [row for _, row in zip(range(needed), evictable)]
        if len(victims) < needed:
            raise ValueError("Selected and in-flight KV rows exceed Hot capacity")

        for victim in victims:
            self.free.append(self.cached.pop(victim))
        misses = []
        for row in unique:
            if row in self.cached:
                self.cached.move_to_end(row)
            else:
                slot = self.free.popleft()
                self.cached[row] = slot
                misses.append((row, slot))
        self.readers.update(unique.keys())
        return ReadPlan(
            tuple(self.cached[row] for row in selected),
            tuple(misses),
            frozenset(unique),
        )

    def retire(self, plan: ReadPlan) -> None:
        for row in plan.protected:
            self.readers[row] -= 1
            if self.readers[row] == 0:
                del self.readers[row]


def test_shared_prefix_uses_one_slot_and_one_copy():
    pool = GlobalLRUReference(2)
    shared = SourceRow(layer=0, page=4, generation=1)

    plan = pool.plan([shared, shared])

    assert plan.slots == (0, 0)
    assert plan.misses == ((shared, 0),)


def test_eviction_respects_recency_across_layers():
    pool = GlobalLRUReference(2)
    first, second, arriving = (
        SourceRow(layer, page=4, generation=1) for layer in range(3)
    )
    pool.retire(pool.plan([first, second]))
    pool.retire(pool.plan([first]))

    assert pool.plan([arriving]).misses == ((arriving, 1),)
    assert tuple(pool.cached) == (first, arriving)


def test_inflight_rows_are_protected_and_capacity_failure_is_atomic():
    pool = GlobalLRUReference(2)
    active, idle, arriving = (SourceRow(0, page, generation=1) for page in (4, 5, 6))
    active_read = pool.plan([active])
    idle_read = pool.plan([idle])

    with pytest.raises(ValueError, match="exceed Hot capacity"):
        pool.plan([arriving])
    assert tuple(pool.cached) == (active, idle)

    pool.retire(idle_read)
    assert pool.plan([arriving]).misses == ((arriving, 1),)
    assert pool.cached[active] == active_read.slots[0]


def test_recycled_host_page_is_a_miss():
    pool = GlobalLRUReference(1)
    previous = SourceRow(layer=0, page=4, generation=1)
    recycled = SourceRow(layer=0, page=4, generation=2)
    pool.retire(pool.plan([previous]))

    assert pool.plan([recycled]).misses == ((recycled, 0),)


def test_tensor_planner_matches_reference_through_reuse_and_overflow():
    capacity = 7
    pool = GlobalLRUReference(capacity)
    keys = torch.full((capacity,), -1)
    lru = torch.arange(capacity)
    rng = Random(0)
    universe = [
        SourceRow(layer, page, generation)
        for layer in range(2)
        for page in range(5)
        for generation in range(2)
    ]
    encoded = {row: index for index, row in enumerate(universe)}
    pending = []

    for _ in range(100):
        if pending and rng.random() < 0.65:
            pool.retire(pending.pop(0))

        selected = rng.choices(universe, k=rng.randint(1, capacity + 2))
        padding = torch.tensor([encoded[row] for row in selected] + [-1])
        protected = torch.zeros(capacity, dtype=torch.bool)
        for row in pool.readers:
            protected[pool.cached[row]] = True
        result = plan_global_hot(padding, keys, lru, protected)
        try:
            expected = pool.plan(selected)
        except ValueError:
            assert result.overflow
            assert not result.misses.any()
            assert (result.slots == -1).all()
            torch.testing.assert_close(result.next_keys, keys)
            torch.testing.assert_close(result.next_lru, lru)
            continue

        assert not result.overflow
        assert result.slots.tolist() == [*expected.slots, -1]
        assert list(
            zip(padding[result.misses].tolist(), result.slots[result.misses].tolist())
        ) == [(encoded[row], slot) for row, slot in expected.misses]
        keys, lru = result.next_keys, result.next_lru
        assert [keys[slot].item() for slot in lru if keys[slot] >= 0] == [
            encoded[row] for row in pool.cached
        ]
        pending.append(expected)


def test_tensor_planner_fullgraph_reads_updated_metadata_and_pool_state():
    plan = torch.compile(plan_global_hot, backend="eager", fullgraph=True)
    selected = torch.tensor([7, 7, -1, -1])
    keys = torch.full((4,), -1)
    lru = torch.arange(4)
    protected = torch.zeros(4, dtype=torch.bool)

    first = plan(selected, keys, lru, protected)
    assert first.misses.tolist() == [True, False, False, False]
    keys.copy_(first.next_keys)
    lru.copy_(first.next_lru)

    selected.copy_(torch.tensor([7, 3, 3, -1]))
    next_plan = plan(selected, keys, lru, protected)
    assert next_plan.slots.tolist() == [0, 1, 1, -1]
    assert next_plan.misses.tolist() == [False, True, False, False]
