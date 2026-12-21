"""CPU reference for a bounded, causal sparse index over integer token keys.

Each stream owns its own index. A hit points back to the latest occurrence,
so the caller can fetch a variable-length value from its own history. Full
tags prevent false matches after an eviction. There is no fallback scan.
"""

from __future__ import annotations

from array import array
from math import isqrt
from random import Random
from statistics import median
from time import perf_counter


def prime_moduli(minimum: int = 251, tables: int = 2) -> tuple[int, ...]:
    """Find distinct prime table sizes once at construction time."""
    if type(minimum) is not int or minimum < 2 or type(tables) is not int or tables < 1:
        raise ValueError("Expected minimum >= 2 and tables >= 1")
    result = []
    candidate = minimum
    while len(result) < tables:
        if all(candidate % i for i in range(2, isqrt(candidate) + 1)):
            result.append(candidate)
        candidate += 1
    return tuple(result)


class CausalSparseIndex:
    """Direct-mapped tables, one read and one write per table per token.

    For a fixed number of tables both lookup and update are O(1) in sequence
    length. The default composite sizes match the prime control in total slots.
    """

    def __init__(self, moduli: tuple[int, ...] | None = None, *, use_prime_moduli: bool = False):
        if type(use_prime_moduli) is not bool or (use_prime_moduli and moduli is not None):
            raise ValueError("Choose either explicit sizes or use_prime_moduli=True")
        if moduli is None:
            moduli = prime_moduli() if use_prime_moduli else (252, 256)
        if not moduli or any(type(m) is not int or m < 2 for m in moduli):
            raise ValueError("Table sizes must be integers >= 2")
        self.moduli = tuple(moduli)
        self._entries = [(size, array("q", [-1]) * size, array("q", [-1]) * size) for size in self.moduli]
        self.position = 0

    @property
    def cache_bytes(self) -> int:
        """Allocated tag and position bytes, excluding Python object headers."""
        return sum(size * (tags.itemsize + positions.itemsize) for size, tags, positions in self._entries)

    @staticmethod
    def _check_key(key: int) -> None:
        if type(key) is not int or not 0 <= key < 2**63:
            raise ValueError("Expected a nonnegative int64 key")

    def lookup(self, key: int) -> int | None:
        self._check_key(key)
        for size, tags, positions in self._entries:
            slot = key % size
            if tags[slot] == key:
                return positions[slot]
        return None

    def step(self, key: int) -> int | None:
        """Read each old replica before replacing it, reusing the slot address."""
        self._check_key(key)
        previous = None
        for size, tags, positions in self._entries:
            slot = key % size
            if tags[slot] == key:
                previous = positions[slot]
            tags[slot] = key
            positions[slot] = self.position
        self.position += 1
        return previous


def benchmark_index(seed: int = 73, count: int = 4096) -> list[dict]:
    """Matched CPU lookup/update benchmark with one shuffled repeat per key.

    Count collisions of distinct keys over the whole input separately from
    successful delayed reads. Each group has up to 256 writes then 256 queries.
    Only the read/update stream is timed. One warmup precedes five samples.
    """
    if type(count) is not int or not 1 <= count <= 2**31:
        raise ValueError("Expected a positive number of distinct int32 keys")
    rng = Random(seed)
    keys = rng.sample(range(2**31), count)
    stream = []
    expected = []
    for begin in range(0, count, 256):
        block = keys[begin:begin + 256]
        positions = {key: len(stream) + i for i, key in enumerate(block)}
        stream.extend(block)
        expected.extend([None] * len(block))
        rng.shuffle(block)
        stream.extend(block)
        expected.extend(positions[key] for key in block)

    results = []
    for use_prime in (False, True):
        timings = []
        for run in range(6):
            index = CausalSparseIndex(use_prime_moduli=use_prime)
            start = perf_counter()
            seen = [index.step(key) for key in stream]
            seconds = perf_counter() - start
            if run:
                timings.append(seconds)
        moduli = index.moduli
        signatures = {tuple(key % size for size in moduli) for key in keys}
        results.append({
            "variant": "prime" if use_prime else "composite",
            "moduli": list(moduli),
            "slots": sum(moduli),
            "cache_bytes": index.cache_bytes,
            "keys": count,
            "stream_tokens": len(stream),
            "tokens_per_second": len(stream) / median(timings),
            "collisions": count - len(signatures),
            "slot_collisions": sum(count - len({key % size for key in keys}) for size in moduli),
            "recall_exact": sum(a == b and b is not None for a, b in zip(seen, expected)),
            "recall_total": count,
            "false_matches": sum(a is not None and a != b for a, b in zip(seen, expected)),
        })
    return results
