"""Projected sliding-window cache and optional FlashAttention decode backend."""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_with_kvcache as _flash_kvcache
except (ImportError, OSError, RuntimeError):
    _flash_kvcache = None


def _flash_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  lengths: torch.Tensor) -> torch.Tensor:
    # Keys already include position encoding. For one query over its whole
    # window, attention is permutation-invariant once every slot is valid.
    return _flash_kvcache(q, k, v, cache_seqlens=lengths, causal=False)


if _flash_kvcache is not None and hasattr(torch.library, "custom_op"):
    _flash_decode = torch.library.custom_op(
        "viesi::flash_mla_decode", _flash_decode, mutates_args=(), device_types="cuda"
    )

    @_flash_decode.register_fake
    def _flash_decode_fake(q, k, v, lengths):
        return torch.empty_like(q, memory_format=torch.contiguous_format)


class AttnRing:
    """Projected K/V buffers [B,H,W,D] with a zero-copy [B,W,H,D] Flash view."""

    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k = k
        self.v = v
        batch, _, window, head_dim = k.shape
        self.window = window
        self.cache_pos = torch.zeros(1, dtype=torch.long, device=k.device)
        self.cache_seqlens = torch.zeros(batch, dtype=torch.int32, device=k.device)
        self.slots = torch.arange(window, device=k.device)
        self.use_flash = (
            _flash_kvcache is not None
            and hasattr(torch.library, "custom_op")
            and k.is_cuda
            and k.dtype in (torch.float16, torch.bfloat16)
            and 0 < head_dim <= 256
            and head_dim % 8 == 0
            and torch.cuda.get_device_capability(k.device)[0] >= 8
            and not torch.is_grad_enabled()
        )

    @classmethod
    def allocate(cls, batch, heads, window, head_dim, device, dtype) -> AttnRing:
        layout = (batch, window, heads, head_dim)
        k = torch.zeros(layout, device=device, dtype=dtype).transpose(1, 2)
        v = torch.zeros(layout, device=device, dtype=dtype).transpose(1, 2)
        return cls(k, v)

    @property
    def length(self) -> int:
        """Eager diagnostic; decode never calls this property."""
        return min(int(self.cache_pos[0]), self.window)

    def write_tail(self, k: torch.Tensor, v: torch.Tensor, start: int | None) -> None:
        """Commit only the new tail, preserving still-valid prior slots."""
        length = k.shape[2]
        count = min(length, self.window)
        if start is None:
            self.cache_pos.add_(length)
            end = self.cache_pos
            index = self.slots[:count].add(end - count).remainder(self.window)
            self.cache_seqlens.copy_(end.clamp(max=self.window).expand_as(self.cache_seqlens))
        else:
            end = start + length
            index = self.slots[:count].add(end - count).remainder(self.window)
            self.cache_pos.fill_(end)
            self.cache_seqlens.fill_(min(end, self.window))
        self.k.index_copy_(2, index, k[:, :, -count:].detach())
        self.v.index_copy_(2, index, v[:, :, -count:].detach())

    def history(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = self.slots[:count].add(self.cache_pos - count).remainder(self.window)
        return self.k.index_select(2, index), self.v.index_select(2, index)

    def history_valid(self, count: int) -> torch.Tensor:
        return self.slots[:count] >= (count - self.cache_pos)

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        slot = self.cache_pos.remainder(self.window)
        self.k.index_copy_(2, slot, k.detach())
        self.v.index_copy_(2, slot, v.detach())
        self.cache_pos.add_(1)
        self.cache_seqlens.copy_(self.cache_pos.clamp(max=self.window).expand_as(self.cache_seqlens))

    def attend_one(self, q: torch.Tensor) -> torch.Tensor:
        if self.use_flash:
            return _flash_decode(q.transpose(1, 2), self.k.transpose(1, 2),
                                 self.v.transpose(1, 2), self.cache_seqlens).transpose(1, 2)
        bias = torch.where(self.slots < self.cache_seqlens[:, None], 0.0, float("-inf"))
        return F.scaled_dot_product_attention(q, self.k, self.v, attn_mask=bias[:, None, None, :].to(q.dtype))
