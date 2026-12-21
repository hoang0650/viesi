"""Ulysses sequence parallel training for the dense Qwen3 -> VIESI student.

A rank owns a contiguous token shard between blocks. In the mixer, an
all-to-all transposes token sharding to head sharding. Each head sees the
whole sequence in order, including the convolution and SSD state across
shard boundaries. Neither the residual nor the MLP is gathered. Use one
identical packed example per sequence group and average parameter gradients
across the group (e.g. FSDP2). This is orthogonal to parameter sharding.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from viesi.model.hybrid_block import MultiHeadLatentAttention, _blocked_sliding, _flash_sliding
from viesi.model.mamba2_block import Mamba2Block, _causal_conv, _negative_A, _prepare_dt, ssd_scan


def shard_batch(ids, labels, group=None):
    """Slice aligned [batch, time] IDs and *already shifted* next-token targets.

    Shift labels before calling this function so the last query on one rank
    still predicts the first token on the next rank. Pad the final target
    with -100 to preserve the length.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    if ids.ndim != 2 or labels.shape != ids.shape or not ids.size(1) or ids.size(1) % size:
        raise ValueError("Expected matching [batch, time] tensors with time divisible by group size")
    return tuple(t.chunk(size, dim=1)[rank].contiguous() for t in (ids, labels))


def sequence_loss_scale(local_labels, group=None):
    """Weight a local masked mean before FSDP/DDP averages gradients.

    The local loss must use sum / max(1, valid_count) on empty shards.
    """
    count = local_labels.ne(-100).sum()
    total = count.clone()
    dist.all_reduce(total, group=group)
    return count.float() * dist.get_world_size(group) / total.clamp_min(1)


class _Exchange(torch.autograd.Function):
    """Equal-sized rank-major all-to-all is its own adjoint."""

    @staticmethod
    def forward(ctx, data, group):
        ctx.group = group
        output = torch.empty_like(data, memory_format=torch.contiguous_format)
        dist.all_to_all_single(output, data.contiguous(), group=group)
        return output

    @staticmethod
    def backward(ctx, grad):
        return _Exchange.apply(grad, ctx.group), None


@dataclass(frozen=True)
class _Ulysses:
    group: object
    size: int
    rank: int

    def to_heads(self, local, shared=None):
        # [B, T/P, H, D] -> [P, B, T/P, H/P * D] -> [B, T, H/P, D].
        batch, length, heads, width = local.shape
        count = heads // self.size
        packet = local.reshape(batch, length, self.size, count * width).movedim(2, 0)
        if shared is not None:
            # B and C are common to every SSD head. Expand's adjoint sums
            # their per-head-shard gradients after the reverse exchange.
            packet = torch.cat((packet, shared.unsqueeze(0).expand(self.size, -1, -1, -1)), -1)
        received = _Exchange.apply(packet, self.group).transpose(0, 1).reshape(batch, self.size * length, -1)
        local_heads = received[..., :count * width].unflatten(-1, (count, width))
        return local_heads, received[..., count * width:]

    def to_tokens(self, heads):
        # Invert the transpose after the mixer, before the output projection.
        batch, length, count, width = heads.shape
        packet = heads.reshape(batch, self.size, length // self.size, count, width).transpose(0, 1)
        return _Exchange.apply(packet, self.group).movedim(0, 2).reshape(batch, length // self.size, -1)

    def attention(self, layer, x):
        batch, length, _ = x.shape
        q, latent = layer._q_and_latent(layer.norm(x))
        start = self.rank * length
        q = layer.rotate(layer._query(q, batch, length), start)
        k = layer.rotate(layer._keys(latent, batch, length), start)
        v = layer._shape(layer.v_up(latent), batch, length)
        qkv, _ = self.to_heads(torch.cat((q, k, v), dim=-1).transpose(1, 2))
        q, k, v = qkv.transpose(1, 2).chunk(3, dim=-1)
        dropout = layer.dropout_p if layer.training else 0.0
        if layer.use_global_mla:
            if q.is_cuda:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                # Never silently opt into dense scores on long CUDA sequences.
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
        elif q.is_cuda:
            out = _flash_sliding(q, k, v, layer.sliding_window, dropout)
            if out is None:
                # Do not build a dense FlexAttention mask for a 1M sequence.
                out = _blocked_sliding(q, k, v, layer.sliding_window, 0, 0, dropout)
        else:
            out = layer._attend(q, k, v, q_pos0=0, k_pos0=0)
        return x + layer.o_proj(layer.dropout(self.to_tokens(out.transpose(1, 2))))

    def mamba(self, layer, x):
        inner, state, heads = layer.d_inner, layer.d_state, layer.nheads
        local_heads = heads // self.size
        proj = layer.in_proj(layer.norm(x))
        u, gate, bc, dt = proj.split((inner, inner, 2 * state, heads), dim=-1)
        packet = torch.cat((u.unflatten(-1, (heads, layer.headdim)), dt.unsqueeze(-1)), -1)
        full, bc = self.to_heads(packet, shared=bc)
        b, c = bc.chunk(2, dim=-1)
        u, dt = full[..., :-1].flatten(2), full[..., -1]

        def local(t):
            return t.chunk(self.size, 0)[self.rank]

        conv, _ = _causal_conv(u, local(layer.conv_weight), local(layer.conv_bias), None, layer.d_conv)
        u = F.silu(conv).unflatten(-1, (local_heads, layer.headdim))
        a, skip, bias = local(layer.A_log).float(), local(layer.D).float(), local(layer.dt_bias)
        if u.is_cuda:
            # The unfused reference would retain per-token SSD states in
            # autograd. Require the chunk scan for production CUDA training.
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
            y = mamba_chunk_scan_combined(
                u, _prepare_dt(dt.float(), bias, True), _negative_A(a),
                b.unsqueeze(2), c.unsqueeze(2), chunk_size=128, D=skip,
            )
        else:
            y, _ = ssd_scan(u, dt, a, b, c, skip, dt_bias=bias, dt_softplus=True)
        y = self.to_tokens(y) * F.silu(gate)
        return x + layer.out_proj(layer.dropout(y))

    def __call__(self, layer, x):
        if isinstance(layer, Mamba2Block):
            return self.mamba(layer, x)
        return self.attention(layer, x)


def enable_sequence_parallel(core, group=None):
    """Install on a bare ViesiModel before FSDP. No parameters or keys change."""
    if not dist.is_initialized():
        raise RuntimeError("Initialize the process group before enabling sequence parallelism")
    size = dist.get_world_size(group)
    if size == 1:
        return core
    if core.config.spectral_rope or core.config.complex_ssm:
        raise ValueError("Ulysses bypasses the experimental spectral mixers")
    if core.config.use_mod or core.config.use_moe or core.config.use_recurrent_depth or core.config.use_bitlinear:
        raise ValueError("Ulysses requires the dense Qwen3 transplant configuration")
    parallel = _Ulysses(group, size, dist.get_rank(group))
    for layer in core.layers:
        mixer = layer["hybrid"].core
        if isinstance(mixer, Mamba2Block):
            heads = mixer.nheads
        elif isinstance(mixer, MultiHeadLatentAttention) and not mixer.zeta_rope:
            heads = mixer.num_heads
        else:
            raise ValueError("Sequence parallelism requires Mamba-2 or standard MLA")
        if heads % size:
            raise ValueError(f"Sequence group size {size} must divide each head count, got {heads}")
    for layer in core.layers:
        layer["hybrid"].sequence_parallel = parallel
    return core
