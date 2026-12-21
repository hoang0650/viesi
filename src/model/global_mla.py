"""Exact paged causal MLA. Project only a bounded block of the latent history."""
from __future__ import annotations

import torch
import torch.nn.functional as F

# The fused kernel tiles scores in SRAM. These bounds are for the external
# projection and online merge, not for a dense query-by-key score tensor.
_FLASH_TILE = 8192
_QUERY_TILE = 128
_KEY_TILE = 1024


class GlobalLatentCache:
    """Immutable latent pages, optionally E4M3 with an independent scale per token."""

    page_size = 1024

    def __init__(self, pages=(), length=0, *, dtype="native", scales=()):
        if dtype not in ("native", "fp8"):
            raise ValueError("Cache dtype must be native or fp8")
        if dtype == "fp8" and not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("FP8 latent cache requires PyTorch with E4M3FN support")
        self.pages = pages
        self.length = length
        self.dtype = dtype
        self.scales = scales
        self.ngram_history = None

    def fork(self):
        clone = GlobalLatentCache(self.pages, self.length, dtype=self.dtype, scales=self.scales)
        # Token history is replaced rather than mutated on append.
        clone.ngram_history = self.ngram_history
        return clone

    def append(self, latent):
        pages = list(self.pages)
        scales = list(self.scales)
        tail = latent.detach()
        if self.dtype == "fp8":
            # Quantize once. Extending a partial page does not requantize old rows.
            limit = torch.finfo(torch.float8_e4m3fn).max
            scale = tail.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / limit
            tail = (tail.float() / scale).clamp(-limit, limit).to(torch.float8_e4m3fn)
        if pages and pages[-1].shape[1] < self.page_size:
            take = min(self.page_size - pages[-1].shape[1], tail.shape[1])
            pages[-1] = torch.cat((pages[-1], tail[:, :take]), dim=1)
            tail = tail[:, take:]
            if self.dtype == "fp8":
                scales[-1] = torch.cat((scales[-1], scale[:, :take]), dim=1)
                scale = scale[:, take:]
        # Native latents are a view of the fused [query, latent] projection.
        pages.extend(x.clone(memory_format=torch.contiguous_format)
                     for x in tail.split(self.page_size, dim=1) if x.shape[1])
        if self.dtype == "fp8":
            scales.extend(x.clone() for x in scale.split(self.page_size, dim=1) if x.shape[1])
        self.pages, self.scales = tuple(pages), tuple(scales)
        self.length += latent.shape[1]

    def blocks(self, dtype, tile):
        """Dequantize one group of pages at a time, never the full prefix."""
        count = max(1, tile // self.page_size)
        for begin in range(0, len(self.pages), count):
            pages = self.pages[begin:begin + count]
            data = pages[0] if len(pages) == 1 else torch.cat(pages, dim=1)
            if self.dtype == "fp8":
                scales = self.scales[begin:begin + count]
                scale = scales[0] if len(scales) == 1 else torch.cat(scales, dim=1)
                data = (data.float() * scale).to(dtype)
            yield data


def _project(layer, latent, offset):
    batch, length = latent.shape[:2]
    k = layer.rotate(layer._keys(latent, batch, length), offset)
    if layer.spectral_rope is not None:
        k = torch.cat((k, layer.spectral_rope.key(latent, offset)), dim=-1)
    return k, layer._shape(layer.v_up(latent), batch, length)


def _flash_kernel(q):
    # SDPA's public API does not return per-row logsumexp. Use its underlying
    # FlashAttention operation only for inference, where no LSE backward is needed.
    if torch.is_grad_enabled():
        return None
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and q.shape[-1] % 8 == 0:
        if (q.shape[-1] <= 256 and torch.cuda.get_device_capability(q.device)[0] >= 8
                and getattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)()):
            return getattr(torch.ops.aten, "_scaled_dot_product_flash_attention", None)
    if q.device.type == "cpu" and q.dtype in (torch.float32, torch.float64, torch.bfloat16):
        return getattr(torch.ops.aten, "_scaled_dot_product_flash_attention_for_cpu", None)
    return None


def _tile(q, k, v, causal, flash, dropout, bias=None, heads=0, copies=None, offset=0):
    if flash is not None:
        out, lse = flash(q, k, v, 0.0, causal)[:2]
        # Some CUDA builds pad statistics to the kernel's sequence alignment.
        return out.float(), lse[..., :q.shape[-2]].float().unsqueeze(-1)

    # Portable, differentiable reference. Scores are bounded by 128 x 1024
    # even when FlashAttention is unavailable. Only the square diagonal tile
    # needs a causal mask, because all earlier blocks precede every query.
    with torch.autocast(device_type=q.device.type, enabled=False):
        # V retains the original head width even when position coordinates
        # are appended to Q and K. A closed gate preserves the content scale.
        scores = (q.float() @ k.float().transpose(-1, -2)) * (v.shape[-1] ** -0.5)
        if bias is not None:
            scores[:, :heads].add_(bias)
        if causal:
            mask = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, -torch.inf)
        if copies is not None:
            # Retain only supported scores, before normalization. The final
            # denominator must include every key tile, including unsupported keys.
            supported = bias[:, 0] > 0
            if causal:
                supported.masked_fill_(mask, False)
            b, row, col = supported.nonzero(as_tuple=True)
            if b.numel():
                copies.append((b, row, col + offset, scores[b, :heads, row, col]))
        lse = scores.logsumexp(-1, keepdim=True)
        weights = (scores - lse).exp()
        if dropout:
            weights = F.dropout(weights, dropout)
        return weights @ v.float(), lse


def _prefix_blocks(cache, latent, begin, tile):
    if cache is not None:
        yield from cache.blocks(latent.dtype, tile)
    if begin:
        yield from latent[:, :begin].split(tile, dim=1)


def retrieval_loss(q, k, pairs, *, head_dim=None):
    """Sum source-position CE over annotated answers, averaging over content heads.

    pairs[b, i] = (destination, source), with (-1, -1) padding. A destination
    at t is predicted by query t-1. Only these rows need explicit FP32 scores.
    The caller normalizes once across data ranks and Global MLA layers.
    """
    dst, src = pairs.unbind(-1)
    pos = (dst - 1).clamp_min(0)
    rows = q.gather(2, pos[:, None, :, None].expand(-1, q.size(1), -1, q.size(3)))
    with torch.autocast(device_type=q.device.type, enabled=False):
        width = q.size(-1) if head_dim is None else head_dim
        scores = (rows.float() @ k.float().transpose(-1, -2)) * (width ** -0.5)
        future = torch.arange(k.size(2), device=q.device) > pos[:, None, :, None]
        scores = scores.masked_fill(future, -torch.inf)
        targets = src[:, None, :].expand(-1, q.size(1), -1)
        return F.cross_entropy(scores.flatten(0, 2), targets.reshape(-1),
                               ignore_index=-1, reduction="sum") / q.size(1)


def global_attention(layer, q, latent, cache, use_cache, *, retrieval=None, ngram=None):
    """Stream strictly past KV blocks and a square causal diagonal for each query block.

    Full causal attention takes quadratic FLOPs. Score tiles stay bounded.
    The optional n-gram reader separately stores token history and builds
    linear-size prefix lookup buffers.
    """
    prefix = cache.length if cache is not None else 0
    dropout = layer.dropout_p if layer.training else 0.0
    if retrieval is not None:
        heads = layer.global_retrieval_heads
        if not heads or cache is not None or use_cache:
            raise ValueError("Retrieval supervision requires uncached Global MLA with retrieval heads")
    if cache is not None and cache.dtype != layer.global_kv_dtype:
        raise ValueError("Start a fresh cache after changing global_kv_dtype")
    # The decoupled branch has unequal QK and V widths. Keep its original
    # content scale and bounded score tiles on every backend.
    spectral = layer.spectral_rope is not None
    if not spectral and torch.is_grad_enabled() and q.is_cuda and cache is None and not use_cache:
        # Keep FlashAttention's native backward for end-to-end training. Exclude
        # the math backend so unsupported shapes cannot silently allocate N x N.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        k, v = _project(layer, latent, 0)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            output = F.scaled_dot_product_attention(
                layer.rotate(q, 0), k, v, is_causal=True, dropout_p=dropout
            )
        if retrieval is not None:
            return output, retrieval_loss(q[:, :heads], k[:, :heads], retrieval)
        return output, None

    # Only the reference kernel accepts a per-row contextual prior.
    flash = _flash_kernel(q) if not spectral and not dropout and ngram is None else None
    q_tile, k_tile = (_FLASH_TILE, _FLASH_TILE) if flash else (_QUERY_TILE, _KEY_TILE)
    if ngram is not None and ngram.keep == 1:
        # One query has a small score vector even over a full projection tile.
        k_tile = _FLASH_TILE
    outputs = []
    annotated_keys = []
    # The terminal reader can request just the trailing queries. The diagonal
    # and rotary positions still use the unpruned latent sequence's offsets.
    start = latent.size(1) - q.size(2)
    for begin in range(start, latent.size(1), q_tile):
        end = min(begin + q_tile, latent.size(1))
        qr = layer.rotate(q[:, :, begin - start:end - start], prefix + begin)
        # Initialize with the diagonal, which always has at least one valid
        # key per row. Every prefix block can then use non-causal FlashAttention.
        k, v = _project(layer, latent[:, begin:end], prefix + begin)
        if retrieval is not None:
            # Diagonal tiles cover every key once, including the shorter tail.
            annotated_keys.append(k[:, :heads])
        bias = None if ngram is None else ngram.bias(prefix + begin, end - begin, prefix + begin, end - begin)
        # A nonterminal reader may need every attention row even when the LM
        # head consumes just one. Do not retain copy scores for earlier tiles.
        collect = ngram is not None and ngram.options.copy_gain and prefix + end > ngram.copy_from
        copies = [] if collect else None
        out, lse = _tile(qr, k, v, True, flash, dropout, bias, layer.global_retrieval_heads,
                         copies, prefix + begin)
        offset = 0
        for part in _prefix_blocks(cache, latent, begin, k_tile):
            k, v = _project(layer, part, offset)
            bias = None if ngram is None else ngram.bias(prefix + begin, end - begin, offset, part.size(1))
            other, part_lse = _tile(qr, k, v, False, flash, dropout, bias, layer.global_retrieval_heads,
                                    copies, offset)
            total = torch.logaddexp(lse, part_lse)
            out = torch.lerp(out, other, (part_lse - total).exp())
            lse = total
            offset += part.shape[1]
        if copies:
            ngram.record_copy(copies, prefix + begin, lse)
        outputs.append(out.to(q.dtype))
    if not outputs:
        # A zero-length query still appends the entire chunk to the cache below.
        outputs.append(q)
    result = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
    if retrieval is not None:
        return result, retrieval_loss(q[:, :heads], torch.cat(annotated_keys, dim=2), retrieval,
                                      head_dim=layer.head_dim)
    if use_cache:
        if cache is None:
            cache = GlobalLatentCache(dtype=layer.global_kv_dtype)
        cache.append(latent)
        if ngram is not None:
            cache.ngram_history = ngram.history()
    return result, cache
