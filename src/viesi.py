from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


def _ste_round_clip(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    rounded = torch.clamp(torch.round(x), min=min_val, max=max_val)
    return x + (rounded - x).detach()


def quantize_weights_ternary(weight: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    scale = weight.detach().abs().mean().clamp_min(eps)
    scaled_w = weight / scale
    q_w = _ste_round_clip(scaled_w, -1.0, 1.0)
    return q_w, scale


def quantize_weights_int_n(weight: torch.Tensor, num_bits: int, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    q_max = float((1 << (num_bits - 1)) - 1)
    scale = (weight.detach().abs().max() / q_max).clamp_min(eps)
    q_w = _ste_round_clip(weight / scale, -q_max, q_max)
    return q_w, scale


def quantize_activations_int_n(x: torch.Tensor, num_bits: int = 8, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    q_max = float((1 << (num_bits - 1)) - 1)
    max_abs = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    scale = max_abs / q_max
    q_x = _ste_round_clip(x / scale, -q_max, q_max)
    return q_x, scale


class BitLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        weight_bits: float = 1.58,
        act_bits: int = 8,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.eps = eps

        self.norm = nn.RMSNorm(in_features, eps=eps)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm(x)
        if self.weight_bits >= 16.0:
            w_eff = self.weight
            x_eff = norm_x
        else:
            if self.act_bits > 0:
                q_x, x_scale = quantize_activations_int_n(norm_x, num_bits=self.act_bits, eps=self.eps)
                x_eff = q_x * x_scale
            else:
                x_eff = norm_x
            if abs(self.weight_bits - 1.58) < 0.2:
                q_w, w_scale = quantize_weights_ternary(self.weight, eps=self.eps)
            else:
                q_w, w_scale = quantize_weights_int_n(self.weight, num_bits=int(round(self.weight_bits)), eps=self.eps)
            w_eff = q_w * w_scale

        out = F.linear(x_eff, w_eff, bias=None)
        if self.bias is not None:
            out = out + self.bias
        return out


@dataclass
class VerifierOutput:
    consistency_score: torch.Tensor
    drift_logit: torch.Tensor
    state_delta_norm: torch.Tensor


class StepVerifierHead(nn.Module):
    def __init__(self, hidden_dim: int, proj_dim: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        mid_dim = proj_dim if proj_dim is not None else max(64, hidden_dim // 2)
        in_dim = hidden_dim * 3
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 2),
        )
        self.anchor_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.anchor_gate = nn.Linear(hidden_dim * 2, 1)

    def forward(
        self,
        h_curr: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
        h_anchor: Optional[torch.Tensor] = None,
    ) -> VerifierOutput:
        if h_prev is None:
            h_prev = torch.zeros_like(h_curr)
        diff = h_curr - h_prev
        prod = h_curr * h_prev
        scores = self.pair_mlp(torch.cat([h_curr, diff, prod], dim=-1))
        consistency_logit = scores[..., :1]
        drift_logit = scores[..., 1:2]

        if h_anchor is not None:
            anchor_ref = self.anchor_proj(h_anchor)
            cos_sim = F.cosine_similarity(h_curr, anchor_ref, dim=-1, eps=1e-6).unsqueeze(-1)
            gate_weight = torch.sigmoid(self.anchor_gate(torch.cat([h_curr, anchor_ref], dim=-1)))
            consistency_logit = consistency_logit + gate_weight * (cos_sim * 2.0)
            drift_logit = drift_logit - gate_weight * cos_sim

        return VerifierOutput(
            consistency_score=torch.sigmoid(consistency_logit),
            drift_logit=drift_logit,
            state_delta_norm=torch.linalg.norm(diff, dim=-1, keepdim=True),
        )

    @staticmethod
    def compute_consistency_loss(verifier_out: VerifierOutput, drift_penalty_weight: float = 0.1) -> torch.Tensor:
        target = torch.ones_like(verifier_out.consistency_score)
        bce = F.binary_cross_entropy(verifier_out.consistency_score.clamp(1e-5, 1.0 - 1e-5), target)
        drift = F.softplus(verifier_out.drift_logit).mean()
        return bce + drift_penalty_weight * drift


@dataclass
class RecurrentDepthConfig:
    hidden_dim: int
    max_loops: int = 3
    early_exit_delta_threshold: float = 0.015
    early_exit_consistency_threshold: float = 0.95
    anchor_trigger_rate_target: float = 0.35
    shared_weights: bool = True
    use_verifier: bool = True
    compile_step: bool = False
    dropout: float = 0.0


@dataclass
class RecurrentDepthOutput:
    hidden_states: torch.Tensor
    carry_state: torch.Tensor
    avg_loops: torch.Tensor
    early_exit_rate: torch.Tensor
    active_anchor_rate: torch.Tensor
    verifier_loss: torch.Tensor


class _LatentRefinementCell(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        inner_dim = hidden_dim * 2
        self.norm = nn.LayerNorm(hidden_dim)
        self.w_gate = nn.Linear(hidden_dim, inner_dim, bias=False)
        self.w_val = nn.Linear(hidden_dim, inner_dim, bias=False)
        self.w_out = nn.Linear(inner_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.w_gate(h)) * self.w_val(h)
        return x + self.w_out(self.dropout(gated))


class RecurrentHiddenSpaceDepthLoop(nn.Module):
    def __init__(self, config: RecurrentDepthConfig) -> None:
        super().__init__()
        self.config = config
        if config.shared_weights:
            self.cells = nn.ModuleList([_LatentRefinementCell(config.hidden_dim, config.dropout)])
        else:
            self.cells = nn.ModuleList(
                [_LatentRefinementCell(config.hidden_dim, config.dropout) for _ in range(max(1, config.max_loops))]
            )
        self.anchor_scorer = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, max(32, config.hidden_dim // 4)),
            nn.GELU(),
            nn.Linear(max(32, config.hidden_dim // 4), 1),
        )
        self.verifier = (
            StepVerifierHead(hidden_dim=config.hidden_dim, dropout=config.dropout)
            if config.use_verifier
            else None
        )

    def _resolve_anchor_mask(self, x: torch.Tensor, anchor_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if anchor_mask is not None:
            return anchor_mask.to(device=x.device, dtype=torch.bool)
        rate = min(max(self.config.anchor_trigger_rate_target, 0.0), 1.0)
        if rate <= 0.0:
            return torch.zeros((bsz, seq_len), device=x.device, dtype=torch.bool)
        if rate >= 1.0:
            return torch.ones((bsz, seq_len), device=x.device, dtype=torch.bool)
        scores = self.anchor_scorer(x).squeeze(-1)
        k = max(1, min(seq_len, int(round(seq_len * rate))))
        topk_idx = torch.topk(scores, k=k, dim=-1).indices
        mask = torch.zeros((bsz, seq_len), device=x.device, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        return mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        carry_state: Optional[torch.Tensor] = None,
        anchor_mask: Optional[torch.Tensor] = None,
        h_anchor_ref: Optional[torch.Tensor] = None,
    ) -> RecurrentDepthOutput:
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        current = (
            0.5 * (hidden_states + carry_state.to(dtype=dtype))
            if carry_state is not None
            else hidden_states
        )
        anchor_ref = h_anchor_ref if h_anchor_ref is not None else hidden_states
        active_tokens = self._resolve_anchor_mask(current, anchor_mask=anchor_mask)
        active_anchor_rate = active_tokens.float().mean()

        max_loops = max(1, self.config.max_loops)
        loops_executed = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
        exited = ~active_tokens
        total_verifier_loss = torch.zeros((), device=device, dtype=torch.float32)
        verifier_steps = 0

        for step_idx in range(max_loops):
            if bool(exited.all()):
                break
            prev_state = current
            cell = self.cells[0] if self.config.shared_weights else self.cells[min(step_idx, len(self.cells) - 1)]
            candidate = cell(prev_state)
            update_mask = (~exited).unsqueeze(-1)
            next_state = torch.where(update_mask, candidate, prev_state)
            loops_executed = loops_executed + (~exited).float()

            rel_delta = torch.linalg.norm(next_state - prev_state, dim=-1) / (
                torch.linalg.norm(prev_state, dim=-1) + 1e-6
            )
            early_exit_cond = rel_delta < self.config.early_exit_delta_threshold

            if self.verifier is not None:
                v_out = self.verifier(h_curr=next_state, h_prev=prev_state, h_anchor=anchor_ref)
                total_verifier_loss = total_verifier_loss + StepVerifierHead.compute_consistency_loss(v_out)
                verifier_steps += 1
                confident = v_out.consistency_score.squeeze(-1) >= self.config.early_exit_consistency_threshold
                early_exit_cond = early_exit_cond & confident

            exited = exited | early_exit_cond
            current = next_state

        avg_loops = loops_executed.mean()
        denom = active_tokens.float().sum().clamp_min(1.0)
        early_exit_rate = (exited & active_tokens).float().sum() / denom
        verifier_loss = (
            total_verifier_loss / max(1, verifier_steps)
            if verifier_steps > 0
            else torch.zeros((), device=device, dtype=torch.float32)
        )
        output_hidden = hidden_states + (current - hidden_states)

        return RecurrentDepthOutput(
            hidden_states=output_hidden.to(dtype=dtype),
            carry_state=current.detach().to(dtype=dtype),
            avg_loops=avg_loops,
            early_exit_rate=early_exit_rate,
            active_anchor_rate=active_anchor_rate,
            verifier_loss=verifier_loss,
        )


@dataclass
class HybridBlockConfig:
    hidden_dim: int
    sliding_window: int = 512
    latent_dim: int = 128
    num_heads: int = 12
    use_bitlinear: bool = True
    weight_bits: float = 1.58
    act_bits: int = 8
    dropout: float = 0.0


def _make_proj(in_dim: int, out_dim: int, cfg: HybridBlockConfig, bias: bool = False) -> nn.Module:
    if cfg.use_bitlinear:
        return BitLinear(in_dim, out_dim, bias=bias, weight_bits=cfg.weight_bits, act_bits=cfg.act_bits)
    return nn.Linear(in_dim, out_dim, bias=bias)


class LinearSSMBlock(nn.Module):
    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__()
        d = config.hidden_dim
        self.norm = nn.RMSNorm(d)
        self.in_proj = _make_proj(d, d * 2, config)
        self.dt_proj = _make_proj(d, d, config, bias=True)
        self.b_proj = _make_proj(d, d, config)
        self.c_proj = _make_proj(d, d, config)
        self.out_proj = _make_proj(d, d, config)
        self.dropout = nn.Dropout(config.dropout)
        self.log_decay = nn.Parameter(torch.full((d,), -1.5))
        self.d_skip = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h_in = self.norm(x)
        u, gate = self.in_proj(h_in).chunk(2, dim=-1)
        u = F.silu(u)
        dt = F.softplus(self.dt_proj(h_in))
        b_vec = self.b_proj(h_in)
        c_vec = self.c_proj(h_in)

        decay_base = -F.softplus(self.log_decay).view(1, 1, dim)
        alpha = torch.exp(decay_base * dt).float()
        bu_f = (b_vec * u).float()
        c_f = c_vec.float()
        u_f = u.float()
        d_skip_f = self.d_skip.float().view(1, dim)

        state = torch.zeros((bsz, dim), device=x.device, dtype=torch.float32)
        ys: List[torch.Tensor] = []
        for t in range(seq_len):
            state = alpha[:, t, :] * state + bu_f[:, t, :]
            ys.append(c_f[:, t, :] * state + d_skip_f * u_f[:, t, :])

        y = torch.stack(ys, dim=1).to(dtype=x.dtype) * F.silu(gate)
        return x + self.out_proj(self.dropout(y))


class SparseSlidingWindowMLA(nn.Module):
    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__()
        d = config.hidden_dim
        self.num_heads = config.num_heads
        self.head_dim = d // config.num_heads
        self.sliding_window = config.sliding_window
        self.latent_dim = config.latent_dim

        self.norm = nn.RMSNorm(d)
        self.q_proj = _make_proj(d, d, config)
        self.kv_down_proj = _make_proj(d, config.latent_dim, config)
        self.k_up_proj = _make_proj(config.latent_dim, d, config)
        self.v_up_proj = _make_proj(config.latent_dim, d, config)
        self.out_proj = _make_proj(d, d, config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        c_kv = self.kv_down_proj(h)
        k = self.k_up_proj(c_kv).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_up_proj(c_kv).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        idx = torch.arange(seq_len, device=x.device)
        allowed = ((idx.unsqueeze(0) <= idx.unsqueeze(1)) & ((idx.unsqueeze(1) - idx.unsqueeze(0)) < self.sliding_window)) | (
            idx.unsqueeze(0) == idx.unsqueeze(1)
        )
        attn_mask = torch.zeros((seq_len, seq_len), device=x.device, dtype=q.dtype).masked_fill(~allowed, float("-inf"))
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask.unsqueeze(0).unsqueeze(0),
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return x + self.out_proj(self.dropout(merged))


class HybridBlock(nn.Module):
    def __init__(self, config: HybridBlockConfig, use_attention: bool = False) -> None:
        super().__init__()
        self.core: nn.Module = SparseSlidingWindowMLA(config) if use_attention else LinearSSMBlock(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x)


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
    dropout: float = 0.0


class _ExpertFFN(nn.Module):
    def __init__(self, cfg: MoDAndMoEConfig) -> None:
        super().__init__()
        d = cfg.hidden_dim
        inner = max(d, int(round(d * cfg.expert_ffn_mult)))
        if cfg.use_bitlinear:
            self.w1: nn.Module = BitLinear(d, inner, bias=False, weight_bits=cfg.weight_bits, act_bits=cfg.act_bits)
            self.w2: nn.Module = BitLinear(d, inner, bias=False, weight_bits=cfg.weight_bits, act_bits=cfg.act_bits)
            self.w3: nn.Module = BitLinear(inner, d, bias=False, weight_bits=cfg.weight_bits, act_bits=cfg.act_bits)
        else:
            self.w1 = nn.Linear(d, inner, bias=False)
            self.w2 = nn.Linear(d, inner, bias=False)
            self.w3 = nn.Linear(inner, d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(self.drop(F.silu(self.w1(x)) * self.w2(x)))


@dataclass
class MoDAndMoEOutput:
    hidden_states: torch.Tensor
    mod_skip_rate: torch.Tensor
    aux_loss: torch.Tensor
    expert_load: torch.Tensor


class MoDAndMoEBlock(nn.Module):
    def __init__(self, config: MoDAndMoEConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim
        self.norm = nn.RMSNorm(d)
        self.mod_router = nn.Linear(d, 1, bias=False)
        self.moe_router = nn.Linear(d, config.num_experts, bias=False)
        self.experts = nn.ModuleList([_ExpertFFN(config) for _ in range(config.num_experts)])

    def forward(self, x: torch.Tensor) -> MoDAndMoEOutput:
        bsz, seq_len, dim = x.shape
        device = x.device
        dtype = x.dtype

        keep_ratio = min(max(self.config.mod_keep_ratio, 0.05), 1.0)
        k_tokens = max(1, min(seq_len, int(round(seq_len * keep_ratio))))

        mod_scores = self.mod_router(self.norm(x)).squeeze(-1)
        mod_probs = torch.sigmoid(mod_scores)
        topk_idx = torch.topk(mod_scores, k=k_tokens, dim=-1).indices
        keep_mask = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool)
        keep_mask.scatter_(-1, topk_idx, True)
        mod_skip_rate = (~keep_mask).float().mean()

        gather_idx = topk_idx.unsqueeze(-1).expand(bsz, k_tokens, dim)
        selected_x = torch.gather(x, dim=1, index=gather_idx)
        selected_gate = torch.gather(mod_probs, dim=1, index=topk_idx).unsqueeze(-1)

        flat_x = selected_x.reshape(-1, dim)
        probs = F.softmax(self.moe_router(self.norm(flat_x)), dim=-1)
        top_k = min(self.config.top_k, self.config.num_experts)
        topk_weights, topk_experts = torch.topk(probs, k=top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        flat_out = torch.zeros_like(flat_x)
        expert_counts = torch.zeros((self.config.num_experts,), device=device, dtype=torch.float32)

        for e_idx, expert in enumerate(self.experts):
            matches = topk_experts == e_idx
            if not bool(matches.any()):
                continue
            token_mask = matches.any(dim=-1)
            w_e = (topk_weights * matches.to(topk_weights.dtype)).sum(dim=-1, keepdim=True)[token_mask]
            raw_e_out = expert(flat_x[token_mask])
            flat_out[token_mask] = flat_out[token_mask] + (raw_e_out * w_e.to(dtype=raw_e_out.dtype)).to(flat_out.dtype)
            expert_counts[e_idx] = token_mask.float().sum()

        moe_out = flat_out.view(bsz, k_tokens, dim) * selected_gate.to(dtype=dtype)
        delta_full = torch.zeros_like(x)
        delta_full.scatter_(dim=1, index=gather_idx, src=moe_out.to(dtype=dtype))
        out = x + delta_full

        expert_load = expert_counts / expert_counts.sum().clamp_min(1.0)
        moe_aux = self.config.num_experts * (expert_load * probs.mean(dim=0)).sum()
        mod_aux = F.mse_loss(mod_probs, torch.full_like(mod_probs, keep_ratio))
        aux_loss = self.config.router_aux_loss_weight * moe_aux + self.config.mod_aux_loss_weight * mod_aux

        return MoDAndMoEOutput(
            hidden_states=out,
            mod_skip_rate=mod_skip_rate,
            aux_loss=aux_loss,
            expert_load=expert_load,
        )


@dataclass
class ViesiConfig:
    vocab_size: int = 32000
    hidden_dim: int = 768
    num_layers: int = 16
    attention_interval: int = 8
    sliding_window: int = 512
    latent_dim: int = 128
    num_heads: int = 12
    tie_embeddings: bool = True
    use_bitlinear: bool = True
    weight_bits: float = 1.58
    act_bits: int = 8
    bitlinear_eps: float = 1e-5
    dropout: float = 0.0
    use_recurrent_depth: bool = True
    verifier_loss_weight: float = 0.1
    mod_moe: MoDAndMoEConfig = field(default_factory=lambda: MoDAndMoEConfig(hidden_dim=768))
    recurrent_depth: RecurrentDepthConfig = field(default_factory=lambda: RecurrentDepthConfig(hidden_dim=768))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ViesiConfig":
        m = dict(data.get("model", {}))
        mm = dict(data.get("mod_moe", {}))
        rd = dict(data.get("recurrent_depth", {}))

        hidden_dim = int(m.get("hidden_dim", 768))
        dropout = float(m.get("dropout", 0.0))
        use_bitlinear = bool(m.get("use_bitlinear", True))
        weight_bits = float(m.get("weight_bits", 1.58))
        act_bits = int(m.get("act_bits", 8))

        mm.setdefault("hidden_dim", hidden_dim)
        mm.setdefault("use_bitlinear", use_bitlinear)
        mm.setdefault("weight_bits", weight_bits)
        mm.setdefault("act_bits", act_bits)
        mm.setdefault("dropout", dropout)

        rd_enabled = bool(rd.pop("enabled", True))
        verifier_loss_weight = float(rd.pop("verifier_loss_weight", 0.1))
        rd.pop("latent_carry_over", None)
        rd.setdefault("hidden_dim", hidden_dim)
        rd.setdefault("dropout", dropout)

        return cls(
            vocab_size=int(m.get("vocab_size", 32000)),
            hidden_dim=hidden_dim,
            num_layers=int(m.get("num_layers", 16)),
            attention_interval=int(m.get("attention_interval", 8)),
            sliding_window=int(m.get("sliding_window", 512)),
            latent_dim=int(m.get("latent_dim", 128)),
            num_heads=int(m.get("num_heads", 12)),
            tie_embeddings=bool(m.get("tie_embeddings", True)),
            use_bitlinear=use_bitlinear,
            weight_bits=weight_bits,
            act_bits=act_bits,
            bitlinear_eps=float(m.get("bitlinear_eps", 1e-5)),
            dropout=dropout,
            use_recurrent_depth=rd_enabled,
            verifier_loss_weight=verifier_loss_weight,
            mod_moe=MoDAndMoEConfig(**mm),
            recurrent_depth=RecurrentDepthConfig(**rd),
        )

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "ViesiConfig":
        with Path(yaml_path).open("r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})


@dataclass
class ViesiOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    verifier_loss: Optional[torch.Tensor] = None
    carry_state: Optional[torch.Tensor] = None
    avg_loops: Optional[torch.Tensor] = None
    early_exit_rate: Optional[torch.Tensor] = None
    active_anchor_rate: Optional[torch.Tensor] = None
    mod_skip_rate: Optional[torch.Tensor] = None


class ViesiModel(nn.Module):
    def __init__(self, config: ViesiConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim
        self.token_embedding = nn.Embedding(config.vocab_size, d)
        self.drop = nn.Dropout(config.dropout)

        hb_cfg = HybridBlockConfig(
            hidden_dim=d,
            sliding_window=config.sliding_window,
            latent_dim=config.latent_dim,
            num_heads=config.num_heads,
            use_bitlinear=config.use_bitlinear,
            weight_bits=config.weight_bits,
            act_bits=config.act_bits,
            dropout=config.dropout,
        )
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "hybrid": HybridBlock(
                            hb_cfg,
                            use_attention=(config.attention_interval > 0 and ((i + 1) % config.attention_interval == 0)),
                        ),
                        "mod_moe": MoDAndMoEBlock(config.mod_moe),
                    }
                )
                for i in range(config.num_layers)
            ]
        )
        self.recurrent_depth = (
            RecurrentHiddenSpaceDepthLoop(config.recurrent_depth) if config.use_recurrent_depth else None
        )
        self.final_norm = nn.RMSNorm(d)
        self.lm_head = None if config.tie_embeddings else nn.Linear(d, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        carry_state: Optional[torch.Tensor] = None,
        anchor_mask: Optional[torch.Tensor] = None,
    ) -> ViesiOutput:
        h = self.drop(self.token_embedding(input_ids))
        anchor_ref = h
        total_aux = torch.zeros((), device=h.device, dtype=torch.float32)
        skip_rates = []

        for layer in self.layers:
            h = layer["hybrid"](h)
            mm_out = layer["mod_moe"](h)
            h = mm_out.hidden_states
            total_aux = total_aux + mm_out.aux_loss
            skip_rates.append(mm_out.mod_skip_rate)

        avg_aux_loss = total_aux / max(1, len(self.layers))
        avg_skip_rate = torch.stack(skip_rates).mean() if skip_rates else torch.zeros((), device=h.device)

        verifier_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        next_carry: Optional[torch.Tensor] = None
        avg_loops = torch.zeros((), device=h.device, dtype=torch.float32)
        early_exit_rate = torch.zeros((), device=h.device, dtype=torch.float32)
        active_anchor_rate = torch.zeros((), device=h.device, dtype=torch.float32)

        if self.recurrent_depth is not None:
            rd_out = self.recurrent_depth(
                hidden_states=h,
                carry_state=carry_state,
                anchor_mask=anchor_mask,
                h_anchor_ref=anchor_ref,
            )
            h = rd_out.hidden_states
            next_carry = rd_out.carry_state
            avg_loops = rd_out.avg_loops
            early_exit_rate = rd_out.early_exit_rate
            active_anchor_rate = rd_out.active_anchor_rate
            verifier_loss = rd_out.verifier_loss

        logits = (
            self.lm_head(self.final_norm(h))
            if self.lm_head is not None
            else F.linear(self.final_norm(h), self.token_embedding.weight)
        )
        loss: Optional[torch.Tensor] = None
        if labels is not None:
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            loss = (
                ce_loss
                + avg_aux_loss.to(dtype=ce_loss.dtype)
                + self.config.verifier_loss_weight * verifier_loss.to(dtype=ce_loss.dtype)
            )

        return ViesiOutput(
            logits=logits,
            loss=loss,
            aux_loss=avg_aux_loss,
            verifier_loss=verifier_loss,
            carry_state=next_carry,
            avg_loops=avg_loops,
            early_exit_rate=early_exit_rate,
            active_anchor_rate=active_anchor_rate,
            mod_skip_rate=avg_skip_rate,
        )


class ViesiClient:
    """High-level standalone Python client for `import viesi`."""

    def __init__(self, model: ViesiModel, device: Optional[torch.device] = None) -> None:
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()

    @classmethod
    def from_config(cls, config: Union[ViesiConfig, Dict[str, Any]], device: Optional[str] = None) -> "ViesiClient":
        cfg = config if isinstance(config, ViesiConfig) else ViesiConfig.from_dict(config)
        target_dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls(ViesiModel(cfg), device=target_dev)

    @classmethod
    def from_preset(cls, preset: str = "balanced", configs_dir: Union[str, Path] = "configs", device: Optional[str] = None) -> "ViesiClient":
        path = Path(configs_dir) / f"{preset}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Preset config not found: {path}")
        return cls.from_config(ViesiConfig.from_yaml(path), device=device)

    @classmethod
    def load_checkpoint(cls, checkpoint_dir: Union[str, Path], device: Optional[str] = None) -> "ViesiClient":
        ckpt_dir = Path(checkpoint_dir)
        cfg_file = ckpt_dir / "viesi_config.json"
        weights_file = ckpt_dir / "viesi_weights.pt"
        if not cfg_file.exists() or not weights_file.exists():
            raise FileNotFoundError(f"Missing viesi_config.json or viesi_weights.pt in {ckpt_dir}")
        cfg_dict = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg = ViesiConfig.from_dict(cfg_dict)
        model = ViesiModel(cfg)
        state = torch.load(weights_file, map_location="cpu")
        model.load_state_dict(state)
        target_dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model, device=target_dev)

    def save_checkpoint(self, checkpoint_dir: Union[str, Path]) -> Path:
        out_dir = Path(checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_payload = {
            "model": {
                "vocab_size": self.model.config.vocab_size,
                "hidden_dim": self.model.config.hidden_dim,
                "num_layers": self.model.config.num_layers,
                "attention_interval": self.model.config.attention_interval,
                "sliding_window": self.model.config.sliding_window,
                "latent_dim": self.model.config.latent_dim,
                "num_heads": self.model.config.num_heads,
                "tie_embeddings": self.model.config.tie_embeddings,
                "use_bitlinear": self.model.config.use_bitlinear,
                "weight_bits": self.model.config.weight_bits,
                "act_bits": self.model.config.act_bits,
                "bitlinear_eps": self.model.config.bitlinear_eps,
                "dropout": self.model.config.dropout,
            },
            "mod_moe": {
                "num_experts": self.model.config.mod_moe.num_experts,
                "top_k": self.model.config.mod_moe.top_k,
                "expert_ffn_mult": self.model.config.mod_moe.expert_ffn_mult,
                "mod_keep_ratio": self.model.config.mod_moe.mod_keep_ratio,
                "router_aux_loss_weight": self.model.config.mod_moe.router_aux_loss_weight,
                "mod_aux_loss_weight": self.model.config.mod_moe.mod_aux_loss_weight,
            },
            "recurrent_depth": {
                "enabled": self.model.config.use_recurrent_depth,
                "verifier_loss_weight": self.model.config.verifier_loss_weight,
                "max_loops": self.model.config.recurrent_depth.max_loops,
                "early_exit_delta_threshold": self.model.config.recurrent_depth.early_exit_delta_threshold,
                "early_exit_consistency_threshold": self.model.config.recurrent_depth.early_exit_consistency_threshold,
                "anchor_trigger_rate_target": self.model.config.recurrent_depth.anchor_trigger_rate_target,
                "shared_weights": self.model.config.recurrent_depth.shared_weights,
                "use_verifier": self.model.config.recurrent_depth.use_verifier,
                "compile_step": self.model.config.recurrent_depth.compile_step,
            },
        }
        (out_dir / "viesi_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
        torch.save(self.model.state_dict(), out_dir / "viesi_weights.pt")
        return out_dir

    def fit_step(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        out = self.model(input_ids=input_ids.to(self.device), labels=labels.to(self.device))
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()
        self.model.eval()
        return {
            "loss": float(out.loss.detach().cpu()),
            "aux_loss": float(out.aux_loss.detach().cpu()) if out.aux_loss is not None else 0.0,
            "verifier_loss": float(out.verifier_loss.detach().cpu()) if out.verifier_loss is not None else 0.0,
        }

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        carry_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        self.model.eval()
        cur_ids = input_ids.to(self.device)
        cur_carry = carry_state.to(self.device) if carry_state is not None else None
        loops: List[float] = []
        exits: List[float] = []

        for _ in range(max_new_tokens):
            out = self.model(input_ids=cur_ids, carry_state=cur_carry)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            if out.carry_state is not None:
                cur_carry = out.carry_state[:, -1:, :]
            if out.avg_loops is not None:
                loops.append(float(out.avg_loops.cpu()))
            if out.early_exit_rate is not None:
                exits.append(float(out.early_exit_rate.cpu()))

        return {
            "token_ids": cur_ids,
            "carry_state": cur_carry,
            "mean_avg_loops": sum(loops) / len(loops) if loops else 0.0,
            "mean_early_exit_rate": sum(exits) / len(exits) if exits else 0.0,
        }


__all__ = [
    "BitLinear",
    "VerifierOutput",
    "StepVerifierHead",
    "RecurrentDepthConfig",
    "RecurrentDepthOutput",
    "RecurrentHiddenSpaceDepthLoop",
    "HybridBlockConfig",
    "LinearSSMBlock",
    "SparseSlidingWindowMLA",
    "HybridBlock",
    "MoDAndMoEConfig",
    "MoDAndMoEOutput",
    "MoDAndMoEBlock",
    "ViesiConfig",
    "ViesiOutput",
    "ViesiModel",
    "ViesiClient",
]
