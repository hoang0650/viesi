"""Optional inference prior for content heads in the last Global MLA layer."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F


def record_support(history, keys, *, record, separator, eos):
    """Closed-world key membership on token records with reserved delimiters.

    Match an entire key, followed by at least one value token and a terminator
    before the next record. No query or target tokens belong in history.
    """
    if (history.ndim != 2 or keys.ndim != 2 or not keys.size(1)
            or history.size(0) != keys.size(0) or history.device != keys.device
            or history.dtype != torch.long or keys.dtype != torch.long):
        raise ValueError("Expected matching batches of token IDs and nonempty keys")
    if len({record, separator, eos}) != 3 or any(keys.eq(t).any() for t in (record, separator, eos)):
        raise ValueError("Use three distinct reserved delimiters outside the key alphabet")
    width = keys.size(1) + 2
    if history.size(1) < width + 2:
        return torch.zeros(history.size(0), dtype=torch.bool, device=history.device)
    prefixes = history[:, :-2].unfold(1, width, 1)
    matches = (prefixes[:, :, 0] == record) & (prefixes[:, :, -1] == separator)
    matches &= (prefixes[:, :, 1:-1] == keys[:, None]).all(-1)
    values = history[:, width:]
    # Find the first boundary at or after each candidate value position.
    boundaries = (values == record) | (values == eos) | (values == separator)
    pos = torch.arange(values.size(1), device=history.device)
    nxt = torch.where(boundaries, pos, values.size(1) - 1).flip(1).cummin(1).values.flip(1)
    complete = ~boundaries & (values.gather(1, nxt) == eos)
    return (matches & complete[:, :-1]).any(1)


@dataclass(frozen=True)
class NGramMemory:
    """Favor continuations of unambiguous repeated token sequences.

    With latest=True, prefer the most recent continuation of the longest
    exact suffix of length order through window. One token can receive bias.
    No vocabulary or text-format assumptions. The optional copy term uses
    supported attention mass to bias logits. Greedy decoding is unchanged.
    """
    gain: float = 5.
    order: int = 4
    window: int = 36
    min_matches: int = 1
    continuation_gain: float = 0.
    copy_gain: float = 0.
    latest: bool = False

    def __post_init__(self):
        if not math.isfinite(self.gain) or self.gain <= 0:
            raise ValueError("Expected a finite positive n-gram gain")
        if type(self.order) is not int or type(self.window) is not int or min(self.order, self.window) < 1:
            raise ValueError("Expected positive integer n-gram order and window")
        if type(self.min_matches) is not int or not 1 <= self.min_matches <= self.window:
            raise ValueError("min_matches must be between one and the n-gram window")
        if not math.isfinite(self.continuation_gain) or self.continuation_gain < 0:
            raise ValueError("Expected a finite nonnegative continuation gain")
        if not math.isfinite(self.copy_gain) or self.copy_gain < 0:
            raise ValueError("Expected a finite nonnegative copy gain")
        if type(self.latest) is not bool:
            raise ValueError("latest must be a boolean")
        if self.latest and (self.window < self.order or self.min_matches != 1 or self.continuation_gain):
            raise ValueError("latest requires window >= order, min_matches=1 and continuation_gain=0")

    def links(self, ids):
        """At each gram end, return the prior continuation index or -1.

        A stable lexicographic sort keeps identical grams in chronological order.
        Only the second occurrence qualifies unless latest is on. Future tokens never
        invalidate an earlier link. Compare full token IDs without hash collisions.
        """
        batch, length = ids.shape
        if length <= self.order:
            return torch.full_like(ids, -1, dtype=torch.long)
        grams = ids.unfold(1, self.order, 1)
        # Pack into a signed int64 only when every ID fits its field. The
        # fallback handles large vocabularies, negative IDs and long grams.
        packed = ids if self.order == 1 else None
        if 1 < self.order <= 8 and batch and ids.device.type == "cpu":
            bits = 63 // self.order
            low, high = torch.aminmax(ids)
            if low.item() >= 0 and high.item() < 1 << bits:
                packed = grams[:, :, 0].long().clone()
                for column in grams.unbind(-1)[1:]:
                    packed.bitwise_left_shift_(bits).bitwise_or_(column)
        if packed is not None:
            values, idx = packed.sort(dim=1, stable=True)
            same = values[:, 1:] == values[:, :-1]
        else:
            idx = torch.arange(grams.size(1), device=ids.device).expand(batch, -1)
            for column in reversed(grams.unbind(-1)):
                idx = idx.gather(1, column.gather(1, idx).argsort(dim=1, stable=True))
            sorted_grams = grams.gather(1, idx[..., None].expand_as(grams))
            same = (sorted_grams[:, 1:] == sorted_grams[:, :-1]).all(-1)
        valid = same if self.latest else same & ~F.pad(same[:, :-1], (1, 0))
        previous = torch.where(valid, idx[:, :-1] + self.order, -1)
        links = torch.full_like(idx, -1).scatter(1, idx[:, 1:], previous)
        return F.pad(links, (self.order - 1, 0), value=-1)

    def _longest(self, tokens, links):
        """Extend exact equivalence classes by one token at each depth.

        An intervening occurrence of the same gram can diverge. Group prior
        continuations by both the gram and the actual next token, so that
        a more recent partial match cannot hide an older complete match.
        Each pass uses linear scratch space and only reads earlier entries.
        """
        result = []
        for row, prior in zip(tokens.tolist(), links.tolist()):
            best = prior.copy()
            for width in range(self.order, min(self.window, len(row) - 1)):
                # Two grams have the same representative iff they are equal.
                # The preceding link points one past the prior gram's end.
                group = list(range(len(row)))
                extended = [-1] * len(row)
                last = {}
                for q in range(width, len(row)):
                    source = prior[q - 1]
                    if source >= 0:
                        group[q - 1] = group[source - 1]
                    key = (group[q - 1], row[q])
                    if key in last:
                        best[q] = extended[q] = last[key]
                    last[key] = q + 1
                if max(extended) < 0:
                    break
                prior = extended
            result.append(best)
        return links.new_tensor(result).reshape_as(links)

    def _decode_latest(self, tokens, match, tail):
        """Filter the new gram's prior occurrences by successive preceding tokens."""
        width = self.order
        # Candidate k points to the continuation, at most the current token.
        k = torch.arange(width, tokens.size(1), device=tokens.device)
        last = torch.where(match, k, -1).amax(1, keepdim=True)
        if tokens.size(0) == 1 and tokens.device.type == "cpu":
            # Every gram in a matching suffix must have a prior link. Try
            # extending its earliest one directly before filtering all hits.
            if last.item() < 0:
                return last, last
            extra = 0
            for source in reversed(tail[0, width-1:].tolist()):
                if source < 0:
                    break
                extra += 1
            if not extra:
                return last, last
            start = tail[0, -extra].item()
            if torch.equal(tokens[0, start:start + extra], tokens[0, -extra:]):
                return last, last.new_full(last.shape, start + extra)
        best = last
        while width < min(self.window, tokens.size(1) - 1):
            match = match[:, 1:] & tokens[:, :-width-1].eq(tokens[:, -width-1:-width])
            k = k[1:]
            source = torch.where(match, k, -1).amax(1, keepdim=True)
            best = torch.where(source >= 0, source, best)
            width += 1
        return last, best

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
                best = last if self.latest else None
                if tokens.size(1) > self.order:
                    grams = tokens.unfold(1, self.order, 1)
                    match = (grams[:, :-1] == grams[:, -1:]).all(-1)
                    if self.latest:
                        last, best = self._decode_latest(tokens, match, tail)
                    else:
                        unique = match.sum(1, keepdim=True) == 1
                        source = match.int().argmax(1, keepdim=True) + self.order
                        last = torch.where(unique, source, last)
                recent = torch.cat((tail, last), dim=1).unsqueeze(1)
                return NGramContext(self, tokens, recent, keep, best)
        links = self.links(tokens)
        recent = F.pad(links, (self.window - 1, 0), value=-1).unfold(1, self.window, 1)
        best = self._longest(tokens, links) if self.latest else None
        return NGramContext(self, tokens, recent, keep, best)


@dataclass
class NGramContext:
    options: NGramMemory
    tokens: torch.Tensor
    recent: torch.Tensor
    keep: int
    best: torch.Tensor | None = None
    copy_from: int = field(default=0, init=False)
    copy_terms: list = field(default_factory=list, init=False, repr=False)

    def record_copy(self, copies, q_start, lse):
        """Normalize once across pages and average probabilities over content heads."""
        for b, row, pos, scores in copies:
            log_z = lse[b, :scores.size(1), row, 0]
            mass = (scores - log_z).exp().mean(dim=1)
            self.copy_terms.append((b, row + q_start, self.tokens[b, pos].long(), mass))

    def add_copy_logits(self, logits):
        """Sum repeated token IDs in the requested suffix. Nothing enters the cache."""
        first = self.tokens.size(1) - logits.size(1)
        for b, q, token, mass in self.copy_terms:
            keep = q >= first
            logits.index_put_((b[keep], q[keep] - first, token[keep]),
                              (mass[keep] * self.options.copy_gain).to(logits.dtype), accumulate=True)

    def history(self):
        # Clone so a small tail cannot pin the entire prefill's link buffer.
        return self.options, self.tokens, self.recent[:, -1, 1:].clone()

    def _interval_bias(self, starts, q, k_start, k_len):
        """For one CPU query, visit supported spans instead of scanning the key tile."""
        opts = self.options
        k_end = k_start + k_len
        active = torch.zeros((starts.size(0), 1, 1, k_len), dtype=torch.bool, device=starts.device)
        check_pair = opts.continuation_gain and q >= 1 and k_end > 2
        follows = torch.zeros_like(active) if check_pair else None
        for b, row in enumerate(starts.tolist()):
            valid = sorted(s for s in row if s >= 0 and s < k_end and s + opts.window > k_start)
            # Any m consecutive equal-width spans intersect from the last
            # start to the first end. Merge their intersections before scoring.
            spans = []
            for first, last in zip(valid, valid[opts.min_matches - 1:]):
                lo, hi = max(k_start, last), min(k_end, first + opts.window)
                if lo >= hi:
                    continue
                if spans and lo <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], hi)
                else:
                    spans.append((lo, hi))
            for lo, hi in spans:
                active[b, 0, 0, lo-k_start:hi-k_start] = True
                if follows is not None and hi > 2:
                    lo = max(2, lo)
                    ids = self.tokens[b]
                    match = ids[lo-2:hi-2] == ids[q-1]
                    match &= ids[lo-1:hi-1] == ids[q]
                    follows[b, 0, 0, lo-k_start:hi-k_start] = match
        bias = active * opts.gain
        if follows is not None:
            bias.add_(follows * opts.continuation_gain)
        return bias

    def bias(self, q_start, q_len, k_start, k_len):
        """Require support from distinct grams, then apply the gain at most once."""
        begin = q_start - (self.tokens.size(1) - self.recent.size(1))
        if self.best is not None:
            chosen = self.best[:, None, begin:begin + q_len, None]
            keys = torch.arange(k_start, k_start + k_len, device=chosen.device)
            return chosen.eq(keys) * self.options.gain
        starts = self.recent[:, begin:begin + q_len]
        if q_len == 1 and starts.device.type == "cpu" and starts.size(0) <= 4 and self.options.window <= 64:
            return self._interval_bias(starts[:, 0], q_start, k_start, k_len)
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
