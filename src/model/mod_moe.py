from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear


@dataclass
class MoDAndMoEConfig:
    hidden_dim: int
    num_experts: int = 8
    top_k: int = 2
    expert_ffn_mult: float = 2.0
    mod_keep_ratio: float = 0.75
    router_aux_loss_weight: float = 0.01
    mod_aux_loss_weight: float = 0.01
    use_bitlinear: bool = True
    weight_bits: float = 1.58
    act_bits: int = 8
    eps: float = 1e-5
    dropout: float = 0.0
    use_mod: bool = True
    use_moe: bool = True
    quantize_activations: bool = True


def _bits_and_mode(bit_mode: Optional[str], weight_bits: float) -> float:
    if bit_mode is None:
        return weight_bits
    mode = bit_mode.strip().lower()
    if mode in {"1.58bit", "1.58", "ternary"}:
        return 1.58
    if mode in {"fp", "fp16", "fp32", "none", "16bit", "bf16"}:
        return 16.0
    return float(mode.replace("bit", ""))


class _ExpertFFN(nn.Module):
    def __init__(self, hidden_dim: int, mult: float, cfg: Optional[MoDAndMoEConfig] = None, dropout: float = 0.0) -> None:
        super().__init__()
        inner = max(hidden_dim, int(round(hidden_dim * mult)))
        if cfg is not None and cfg.use_bitlinear:
            qact = cfg.quantize_activations
            self.w1: nn.Module = BitLinear(hidden_dim, inner, bias=False, weight_bits=cfg.weight_bits, act_bits=cfg.act_bits, eps=cfg.eps, quantize_activations=qact)
            self.w2: nn.Module = BitLinear(hidden_dim, inner, bias=False, weight_bits=cfg.weight_bits, act_bits=cfg.act_bits, eps=cfg.eps, quantize_activations=qact)
            self.w3: nn.Module = BitLinear(inner, hidden_dim, bias=False, weight_bits=cfg.weight_bits, act_bits=cfg.act_bits, eps=cfg.eps, quantize_activations=qact)
        else:
            self.w1 = nn.Linear(hidden_dim, inner, bias=False)
            self.w2 = nn.Linear(hidden_dim, inner, bias=False)
            self.w3 = nn.Linear(inner, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout if cfg is None else cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(self.drop(F.silu(self.w1(x)) * self.w2(x)))


def grouped_expert_forward(
    experts: nn.ModuleList,
    flat_x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_experts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch tokens to experts without a per-expert host sync.

    Expert counts are read once (a single device sync) so only the routed
    tokens hit each expert. That keeps the MoE sparse instead of materializing
    every expert for every token.
    """
    n_tokens, _dim = flat_x.shape
    n_exp = len(experts)
    k = topk_experts.shape[-1]
    token_ids = torch.arange(n_tokens, device=flat_x.device).unsqueeze(1).expand(n_tokens, k).reshape(-1)
    expert_ids = topk_experts.reshape(-1)
    weights = topk_weights.reshape(-1)
    order = torch.argsort(expert_ids, stable=True)
    expert_ids = expert_ids[order]
    token_ids = token_ids[order]
    weights = weights[order]
    counts = torch.bincount(expert_ids, minlength=n_exp)
    ends = torch.cumsum(counts, dim=0).tolist()
    out = torch.zeros_like(flat_x)
    start = 0
    for e_idx, end in enumerate(ends):
        if end == start:
            continue
        sel = token_ids[start:end]
        w = weights[start:end].unsqueeze(-1)
        y = experts[e_idx](flat_x.index_select(0, sel))
        out.index_add_(0, sel, (y * w.to(dtype=y.dtype)).to(dtype=out.dtype))
        start = end
    return out, counts.to(dtype=torch.float32)


@dataclass
class MoDAndMoEOutput:
    hidden_states: torch.Tensor
    mod_skip_rate: torch.Tensor
    aux_loss: torch.Tensor
    expert_load: torch.Tensor
    mod_scores: Optional[torch.Tensor] = None


class MoDAndMoEBlock(nn.Module):
    """Mixture-of-Depths token router plus sparse top-k experts."""

    def __init__(self, config: MoDAndMoEConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim
        self.norm = nn.RMSNorm(d)
        self.mod_router = nn.Linear(d, 1, bias=False) if config.use_mod else None
        if config.use_moe:
            self.moe_router = nn.Linear(d, config.num_experts, bias=False)
            self.experts = nn.ModuleList(
                [_ExpertFFN(d, config.expert_ffn_mult, config, config.dropout) for _ in range(config.num_experts)]
            )
            self.dense = None
        else:
            self.moe_router = None
            self.experts = nn.ModuleList()
            self.dense = _ExpertFFN(d, config.expert_ffn_mult, config, config.dropout)

    def _keep_count(self, seq_len: int) -> int:
        keep_ratio = min(max(self.config.mod_keep_ratio, 0.05), 1.0)
        return max(1, min(seq_len, int(round(seq_len * keep_ratio))))

    def _moe(self, flat_x: torch.Tensor, gates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.moe_router(self.norm(flat_x))
        probs = F.softmax(logits, dim=-1)
        top_k = min(self.config.top_k, self.config.num_experts)
        topk_weights, topk_e = torch.topk(probs, k=top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        flat_out, expert_counts = grouped_expert_forward(self.experts, flat_x, topk_weights, topk_e)
        gated = flat_out * gates.to(dtype=flat_out.dtype)
        expert_load = expert_counts / expert_counts.sum().clamp_min(1.0)
        return gated, expert_load, probs.mean(dim=0)

    def forward(
        self,
        x: torch.Tensor,
        score_cache: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> MoDAndMoEOutput:
        batch, seq_len, dim = x.shape
        device = x.device
        dtype = x.dtype
        if not self.config.use_mod:
            zeros = torch.zeros((), device=x.device, dtype=torch.float32)
            if self.dense is not None:
                y = self.dense(self.norm(x))
                load = torch.zeros(max(1, self.config.num_experts), device=x.device, dtype=torch.float32)
                return MoDAndMoEOutput(x + y, zeros, zeros, load, None)
            ones = torch.ones(batch * seq_len, 1, device=device, dtype=dtype)
            gated, expert_load, _probs_mean = self._moe(x.reshape(-1, dim), ones)
            return MoDAndMoEOutput(x + gated.view(batch, seq_len, dim).to(dtype=dtype), zeros, zeros, expert_load, None)
        keep_ratio = min(max(self.config.mod_keep_ratio, 0.05), 1.0)
        mod_scores = self.mod_router(self.norm(x)).squeeze(-1)
        mod_probs = torch.sigmoid(mod_scores)
        incremental = score_cache is not None and score_cache.numel() > 0
        if incremental:
            all_scores = torch.cat((score_cache, mod_scores), dim=1)
        else:
            all_scores = mod_scores
        total_len = all_scores.shape[1]
        k_tokens = self._keep_count(total_len)
        topk_idx = torch.topk(all_scores, k=k_tokens, dim=-1).indices

        if not incremental:
            keep_mask = torch.zeros((batch, seq_len), device=device, dtype=torch.bool)
            keep_mask.scatter_(-1, topk_idx, True)
            gather_idx = topk_idx.unsqueeze(-1).expand(batch, k_tokens, dim)
            selected = torch.gather(x, dim=1, index=gather_idx)
            selected_gate = torch.gather(mod_probs, dim=1, index=topk_idx).unsqueeze(-1)
            gated, expert_load, probs_mean = self._moe(selected.reshape(-1, dim), selected_gate.reshape(-1, 1))
            delta = torch.zeros_like(x)
            delta.scatter_(dim=1, index=gather_idx, src=gated.view(batch, k_tokens, dim).to(dtype=dtype))
            out = x + delta
        else:
            offset = total_len - seq_len
            positions = torch.arange(seq_len, device=device) + offset
            keep_mask = (topk_idx.unsqueeze(-1) == positions.view(1, 1, -1)).any(dim=1)
            gated, expert_load, probs_mean = self._moe(x.reshape(-1, dim), mod_probs.reshape(-1, 1))
            gated = gated * keep_mask.reshape(-1, 1).to(dtype=gated.dtype)
            out = x + gated.view(batch, seq_len, dim).to(dtype=dtype)

        mod_skip_rate = (~keep_mask).float().mean()
        moe_aux = self.config.num_experts * (expert_load * probs_mean).sum()
        mod_aux = F.mse_loss(mod_probs, torch.full_like(mod_probs, keep_ratio))
        aux_loss = self.config.router_aux_loss_weight * moe_aux + self.config.mod_aux_loss_weight * mod_aux
        stored_scores = all_scores.detach() if (use_cache or incremental) else None
        return MoDAndMoEOutput(
            hidden_states=out,
            mod_skip_rate=mod_skip_rate,
            aux_loss=aux_loss,
            expert_load=expert_load,
            mod_scores=stored_scores,
        )


class VectorizedBitMoE(nn.Module):
    """Top-k MoE with grouped expert GEMMs and no Python loop over tokens.

    This is the standalone expert bank from the 0.3.1 refactor. The backbone
    uses `MoDAndMoEBlock`, which calls the same grouped dispatch after MoD.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 4,
        top_k: int = 2,
        bit_mode: str = "1.58bit",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        weight_bits = _bits_and_mode(bit_mode, 1.58)
        cfg = MoDAndMoEConfig(
            hidden_dim=hidden_size,
            num_experts=num_experts,
            top_k=self.top_k,
            expert_ffn_mult=intermediate_size / float(hidden_size),
            use_bitlinear=weight_bits < 16.0,
            weight_bits=weight_bits,
            dropout=dropout,
        )
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.norm = nn.RMSNorm(hidden_size)
        self.experts = nn.ModuleList(
            [_ExpertFFN(hidden_size, cfg.expert_ffn_mult, cfg, dropout) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        flat = x.reshape(-1, dim)
        probs = F.softmax(self.router(self.norm(flat)), dim=-1)
        topk_weights, topk_experts = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        mixed, _counts = grouped_expert_forward(self.experts, flat, topk_weights, topk_experts)
        return mixed.view(batch, seq_len, dim)
