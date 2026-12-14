from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear_triton import BitLinear
from .ssm_kernel import FastSSMBlock


@dataclass
class HybridBlockConfig:
    hidden_size: int = 512
    num_heads: int = 8
    kv_latent_dim: int = 128
    intermediate_size: int = 1536
    num_experts: int = 4
    top_k: int = 2
    ssm_d_state: int = 64
    bit_mode: str = "1.58bit"
    use_sdpa: bool = True
    dropout: float = 0.0


class MultiHeadLatentAttention(nn.Module):
    """Compact KV-latent attention using PyTorch fused SDPA."""

    def __init__(self, hidden_size: int, num_heads: int, kv_latent_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.kv_latent_dim = kv_latent_dim
        self.dropout = dropout

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.kv_down = nn.Linear(hidden_size, kv_latent_dim, bias=False)
        self.k_up = nn.Linear(kv_latent_dim, hidden_size, bias=False)
        self.v_up = nn.Linear(kv_latent_dim, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        latent = self.kv_down(x)
        k = self.k_up(latent).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(latent).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(merged)


class VectorizedBitMoE(nn.Module):
    """Vectorized top-k Mixture of Experts using BitLinear projections (zero Python expert loops)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 4,
        top_k: int = 2,
        bit_mode: str = "1.58bit",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)

        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.w_gate = BitLinear(hidden_size, intermediate_size * num_experts, bit_mode=bit_mode)
        self.w_up = BitLinear(hidden_size, intermediate_size * num_experts, bit_mode=bit_mode)
        self.w_down = BitLinear(intermediate_size * num_experts, hidden_size, bit_mode=bit_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        router_logits = self.router(x)
        top_vals, top_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
        top_weights = F.softmax(top_vals, dim=-1)

        # Dense-batched expert bank projection followed by top-k routing mask
        g = F.silu(self.w_gate(x)).view(bsz, seq_len, self.num_experts, self.intermediate_size)
        u = self.w_up(x).view(bsz, seq_len, self.num_experts, self.intermediate_size)
        expert_out = self.w_down((g * u).view(bsz, seq_len, self.num_experts * self.intermediate_size))
        expert_out = expert_out.view(bsz, seq_len, 1, d_model).expand(bsz, seq_len, self.num_experts, d_model)

        routing_mask = torch.zeros((bsz, seq_len, self.num_experts), device=x.device, dtype=top_weights.dtype)
        routing_mask.scatter_(-1, top_idx, top_weights)
        mixed = (expert_out * routing_mask.unsqueeze(-1).to(expert_out.dtype)).sum(dim=2)
        return mixed


class HybridBlock(nn.Module):
    """Hybrid SSM + MLA + Vectorized BitLinear MoE block."""

    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__()
        self.config = config
        self.norm1 = nn.RMSNorm(config.hidden_size) if hasattr(nn, "RMSNorm") else nn.LayerNorm(config.hidden_size)
        self.ssm = FastSSMBlock(d_model=config.hidden_size, d_state=config.ssm_d_state)
        self.mla = MultiHeadLatentAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            kv_latent_dim=config.kv_latent_dim,
            dropout=config.dropout,
        )
        self.norm2 = nn.RMSNorm(config.hidden_size) if hasattr(nn, "RMSNorm") else nn.LayerNorm(config.hidden_size)
        self.moe = VectorizedBitMoE(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_experts=config.num_experts,
            top_k=config.top_k,
            bit_mode=config.bit_mode,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        seq_mix = 0.5 * self.ssm(h) + 0.5 * self.mla(h)
        x = x + seq_mix
        x = x + self.moe(self.norm2(x))
        return x
