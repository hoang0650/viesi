"""Optional inference prior for content heads in the last Global MLA layer."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class NGramMemory:
    """Favor continuations of unambiguous repeated token sequences.

    No vocabulary or text-format assumptions. The prior never generates or
    copies tokens directly. It only changes attention scores on content heads.
    """
    gain: float = 5.
    order: int = 4
    window: int = 36
    min_matches: int = 1
    continuation_gain: float = 0.

    def __post_init__(self):
        if not math.isfinite(self.gain) or self.gain <= 0:
            raise ValueError("Expected a finite positive n-gram gain")
        if type(self.order) is not int or type(self.window) is not int or min(self.order, self.window) < 1:
            raise ValueError("Expected positive integer n-gram order and window")
        if type(self.min_matches) is not int or not 1 <= self.min_matches <= self.window:
            raise ValueError("min_matches must be between one and the n-gram window")
        if not math.isfinite(self.continuation_gain) or self.continuation_gain < 0:
            raise ValueError("Expected a finite nonnegative continuation gain")

    def links(self, ids):
        """At each gram end, return the start of its sole prior continuation or -1.

        A stable lexicographic sort keeps identical grams in chronological order.
        Only the second occurrence qualifies. A later occurrence can never
        invalidate an earlier link. Compare full token IDs without hash collisions.
        """
        batch, length = ids.shape
        if length <= self.order:
            return torch.full_like(ids, -1, dtype=torch.long)
        grams = ids.unfold(1, self.order, 1)
        idx = torch.arange(grams.size(1), device=ids.device).expand(batch, -1)
        for column in reversed(grams.unbind(-1)):
            idx = idx.gather(1, column.gather(1, idx).argsort(dim=1, stable=True))
        sorted_grams = grams.gather(1, idx[..., None].expand_as(grams))
        same = (sorted_grams[:, 1:] == sorted_grams[:, :-1]).all(-1)
        second = same & ~F.pad(same[:, :-1], (1, 0))
        previous = torch.where(second, idx[:, :-1] + self.order, -1)
        links = torch.full_like(idx, -1).scatter(1, idx[:, 1:], previous)
        return F.pad(links, (self.order - 1, 0), value=-1)

    def prepare(self, ids, cache, keep):
        history = None if cache is None else cache.ngram_history
        if history is None:
            if cache is not None and cache.length:
                raise ValueError("Start a fresh cache after enabling n-gram memory")
            tokens = ids.detach().clone()
        else:
            options, old, tail = history
            if options != self or old.size(1) != cache.length:
                raise ValueError("Start a fresh cache after changing n-gram memory")
            tokens = torch.cat((old, ids), dim=1)
            if ids.size(1) == 1:
                # Only the new gram needs a lookup during decode. Reuse the
                # previous window's links instead of sorting the prefix again.
                last = torch.full((ids.size(0), 1), -1, dtype=torch.long, device=ids.device)
                if tokens.size(1) > self.order:
                    grams = tokens.unfold(1, self.order, 1)
                    match = (grams[:, :-1] == grams[:, -1:]).all(-1)
                    unique = match.sum(1, keepdim=True) == 1
                    source = match.int().argmax(1, keepdim=True) + self.order
                    last = torch.where(unique, source, last)
                recent = torch.cat((tail, last), dim=1).unsqueeze(1)
                return NGramContext(self, tokens, recent, keep)
        links = self.links(tokens)
        recent = F.pad(links, (self.window - 1, 0), value=-1).unfold(1, self.window, 1)
        return NGramContext(self, tokens, recent, keep)


@dataclass
class NGramContext:
    options: NGramMemory
    tokens: torch.Tensor
    recent: torch.Tensor
    keep: int

    def history(self):
        # Clone so a small tail cannot pin the entire prefill's link buffer.
        return self.options, self.tokens, self.recent[:, -1, 1:].clone()

    def bias(self, q_start, q_len, k_start, k_len):
        """Require support from distinct grams, then apply the gain at most once."""
        begin = q_start - (self.tokens.size(1) - self.recent.size(1))
        starts = self.recent[:, begin:begin + q_len]
        ends = torch.where(starts.ge(0), starts + self.options.window, starts)
        events = torch.zeros((*starts.shape[:2], k_len + 1), dtype=torch.int32, device=starts.device)
        one = torch.ones_like(starts, dtype=events.dtype)
        events.scatter_add_(2, (starts - k_start).clamp(0, k_len), one)
        events.scatter_add_(2, (ends - k_start).clamp(0, k_len), -one)
        active = events[:, :, :-1].cumsum(2, dtype=events.dtype) >= self.options.min_matches
        bias = active * self.options.gain
        if self.options.continuation_gain:
            # A query at q predicts q+1. Within supported continuations only,
            # favor k when the two tokens immediately before it match q-1:q+1.
            # Use absolute history so a page or chunk boundary never resets the pair.
            q, k = max(q_start, 1), max(k_start, 2)
            qe, ke = q_start + q_len, k_start + k_len
            if q < qe and k < ke:
                ids = self.tokens
                match = ids[:, q-1:qe-1, None] == ids[:, None, k-2:ke-2]
                match &= ids[:, q:qe, None] == ids[:, None, k-1:ke-1]
                match &= active[:, q-q_start:, k-k_start:]
                bias[:, q-q_start:, k-k_start:].add_(match * self.options.continuation_gain)
        return bias[:, None]
