from __future__ import annotations

from dataclasses import dataclass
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
    dropout: float = 0.0


class _ExpertFFN(nn.Module):
    def __init__(self, hidden_dim: int, mult: float, use_bitlinear: bool, dropout: float) -> None:
        super().__init__()
        inner = max(hidden_dim, int(round(hidden_dim * mult)))
        proj = BitLinear if use_bitlinear else nn.Linear
        self.w1 = proj(hidden_dim, inner, bias=False)
        self.w2 = proj(hidden_dim, inner, bias=False)
        self.w3 = proj(inner, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(self.drop(F.silu(self.w1(x)) * self.w2(x)))


@dataclass
class MoDAndMoEOutput:
    hidden_states: torch.Tensor  # [B, T, D]
    mod_skip_rate: torch.Tensor  # scalar tensor
    aux_loss: torch.Tensor  # scalar tensor
    expert_load: torch.Tensor  # [E] normalized load distribution


class MoDAndMoEBlock(nn.Module):
    """Mixture of Depths (MoD) token router + Sparse Top-K Mixture of Experts (MoE)."""

    def __init__(self, config: MoDAndMoEConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim
        self.norm = nn.RMSNorm(d)

        self.mod_router = nn.Linear(d, 1, bias=False)
        self.moe_router = nn.Linear(d, config.num_experts, bias=False)

        self.experts = nn.ModuleList(
            [
                _ExpertFFN(d, config.expert_ffn_mult, config.use_bitlinear, config.dropout)
                for _ in range(config.num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> MoDAndMoEOutput:
        # x: [B, T, D]
        bsz, seq_len, dim = x.shape
        device = x.device
        dtype = x.dtype

        keep_ratio = min(max(self.config.mod_keep_ratio, 0.05), 1.0)
        k_tokens = max(1, min(seq_len, int(round(seq_len * keep_ratio))))

        mod_scores = self.mod_router(self.norm(x)).squeeze(-1)  # [B, T]
        mod_probs = torch.sigmoid(mod_scores)

        # Select top-k tokens per sequence to pass through MoE; remaining tokens bypass
        topk_idx = torch.topk(mod_scores, k=k_tokens, dim=-1).indices  # [B, K]
        keep_mask = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool)
        keep_mask.scatter_(-1, topk_idx, True)

        mod_skip_rate = (~keep_mask).float().mean()

        # Gather selected tokens: [B, K, D]
        gather_idx = topk_idx.unsqueeze(-1).expand(bsz, k_tokens, dim)
        selected_x = torch.gather(x, dim=1, index=gather_idx)
        selected_gate = torch.gather(mod_probs, dim=1, index=topk_idx).unsqueeze(-1)  # [B, K, 1]

        # Sparse Top-K MoE on selected tokens
        flat_x = selected_x.reshape(-1, dim)  # [B*K, D]
        logits = self.moe_router(self.norm(flat_x))  # [B*K, E]
        probs = F.softmax(logits, dim=-1)

        top_k = min(self.config.top_k, self.config.num_experts)
        topk_weights, topk_experts = torch.topk(probs, k=top_k, dim=-1)  # [B*K, top_k]
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        flat_out = torch.zeros_like(flat_x)
        expert_counts = torch.zeros((self.config.num_experts,), device=device, dtype=torch.float32)

        for e_idx, expert in enumerate(self.experts):
            # Mask entries assigned to expert e_idx
            matches = (topk_experts == e_idx)  # [B*K, top_k]
            if not bool(matches.any()):
                continue
            token_mask = matches.any(dim=-1)  # [B*K]
            w_e = (topk_weights * matches.to(topk_weights.dtype)).sum(dim=-1, keepdim=True)[token_mask]
            expert_in = flat_x[token_mask]
            raw_e_out = expert(expert_in)
            expert_out = raw_e_out * w_e.to(dtype=raw_e_out.dtype)
            flat_out[token_mask] = flat_out[token_mask] + expert_out.to(flat_out.dtype)
            expert_counts[e_idx] = token_mask.float().sum()

        moe_out = flat_out.view(bsz, k_tokens, dim) * selected_gate.to(dtype=dtype)

        # Scatter back to [B, T, D]
        delta_full = torch.zeros_like(x)
        delta_full.scatter_(dim=1, index=gather_idx, src=moe_out.to(dtype=dtype))
        out = x + delta_full

        # Auxiliary load balancing losses
        total_assign = expert_counts.sum().clamp_min(1.0)
        expert_load = expert_counts / total_assign
        mean_prob = probs.mean(dim=0)  # [E]
        moe_aux = (self.config.num_experts * (expert_load * mean_prob).sum())

        target_keep = torch.full_like(mod_probs, keep_ratio)
        mod_aux = F.mse_loss(mod_probs, target_keep)

        aux_loss = (
            self.config.router_aux_loss_weight * moe_aux
            + self.config.mod_aux_loss_weight * mod_aux
        )

        return MoDAndMoEOutput(
            hidden_states=out,
            mod_skip_rate=mod_skip_rate,
            aux_loss=aux_loss,
            expert_load=expert_load,
        )
