"""Exact causal attention over a paged, compressed latent history (opt-in)."""
from __future__ import annotations

import torch


class GlobalLatentCache:
    page_size = 1024

    def __init__(self, pages=(), length=0):
        self.pages = pages
        self.length = length

    def fork(self):
        # Pages are immutable; a partial last page is replaced on append.
        return GlobalLatentCache(self.pages, self.length)

    def append(self, latent):
        pages = list(self.pages)
        tail = latent.detach()
        if pages and pages[-1].shape[1] < self.page_size:
            take = min(self.page_size - pages[-1].shape[1], tail.shape[1])
            pages[-1] = torch.cat((pages[-1], tail[:, :take]), dim=1)
            tail = tail[:, take:]
        # Clone: latent is a view into the fused Q/KV projection's storage.
        pages.extend(x.clone(memory_format=torch.contiguous_format)
                     for x in tail.split(self.page_size, dim=1) if x.shape[1])
        self.pages = tuple(pages)
        self.length += latent.shape[1]


def global_attention(layer, q, latent, cache, use_cache):
    """Use online softmax over projected pages, retaining no projected K/V history.

    Maxima and denominators are fp32. Workspace is bounded by the query and
    key tile sizes; total work is still quadratic for a full causal prefill.
    """
    q_len = q.shape[2]
    prefix = cache.length if cache is not None else 0
    if use_cache:
        if cache is None:
            cache = GlobalLatentCache()
        cache.append(latent)
        # Only past tokens are detached. Use the input view in the current
        # forward so K/V projections still train when use_cache is requested.
        source = tuple(_prefix_pages(cache.pages, prefix)) + latent.split(cache.page_size, dim=1)
    else:
        source = (cache.pages if cache is not None else ()) + latent.split(
            GlobalLatentCache.page_size, dim=1
        )
    device = q.device
    batch, heads, _, d = q.shape
    chunk = 128
    scale = d ** -0.5
    outputs = []
    dropout = layer.dropout_p if layer.training else 0.0
    for begin in range(0, q_len, chunk):
        end = min(begin + chunk, q_len)
        qr = q[:, :, begin:end].float()
        shape = (batch, heads, end - begin, 1)
        max_score = torch.full(shape, -torch.inf, device=device)
        normalizer = torch.zeros(shape, device=device)
        numerator = torch.zeros((*shape[:-1], d), device=device)
        query_pos = torch.arange(prefix + begin, prefix + end, device=device)[:, None]
        offset = 0
        for page in source:
            if offset >= prefix + end:
                break
            count = min(page.shape[1], prefix + end - offset)
            part = page[:, :count]
            k = layer._shape(layer.k_up(part), batch, count).float()
            v = layer._shape(layer.v_up(part), batch, count).float()
            score = (qr @ k.transpose(-1, -2)) * scale
            key_pos = torch.arange(offset, offset + count, device=device)[None, :]
            score = score.masked_fill(key_pos > query_pos, -torch.inf)
            maximum = torch.maximum(max_score, score.amax(dim=-1, keepdim=True))
            alpha = (max_score - maximum).exp()
            p = (score - maximum).exp()
            normalizer = normalizer * alpha + p.sum(dim=-1, keepdim=True)
            weights = torch.nn.functional.dropout(p, dropout, training=True) if dropout else p
            numerator = numerator * alpha + weights @ v
            max_score = maximum
            offset += count
        outputs.append((numerator / normalizer).to(q.dtype))
    return torch.cat(outputs, dim=2), cache


def _prefix_pages(pages, length):
    for page in pages:
        if length == 0:
            return
        count = min(page.shape[1], length)
        yield page[:, :count]
        length -= count
