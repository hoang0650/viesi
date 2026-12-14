from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hybrid_block import HybridBlock, HybridBlockConfig
from .mod_moe import MoDAndMoEBlock, MoDAndMoEConfig
from .recurrent_depth import (
    RecurrentDepthConfig,
    RecurrentDepthOutput,
    RecurrentHiddenSpaceDepthLoop,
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
    bitlinear_eps: float = 1e-5
    dropout: float = 0.0
    use_recurrent_depth: bool = True
    verifier_loss_weight: float = 0.1
    mod_moe: MoDAndMoEConfig = field(
        default_factory=lambda: MoDAndMoEConfig(hidden_dim=768)
    )
    recurrent_depth: RecurrentDepthConfig = field(
        default_factory=lambda: RecurrentDepthConfig(hidden_dim=768)
    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ViesiConfig":
        m = dict(data.get("model", {}))
        mm = dict(data.get("mod_moe", {}))
        rd = dict(data.get("recurrent_depth", {}))

        hidden_dim = int(m.get("hidden_dim", 768))
        dropout = float(m.get("dropout", 0.0))
        use_bitlinear = bool(m.get("use_bitlinear", True))

        mm.setdefault("hidden_dim", hidden_dim)
        mm.setdefault("use_bitlinear", use_bitlinear)
        mm.setdefault("dropout", dropout)

        rd_enabled = bool(rd.pop("enabled", True))
        verifier_loss_weight = float(rd.pop("verifier_loss_weight", 0.1))
        rd.pop("latent_carry_over", None)
        rd.setdefault("hidden_dim", hidden_dim)
        rd.setdefault("dropout", dropout)

        mod_moe_cfg = MoDAndMoEConfig(**mm)
        rec_cfg = RecurrentDepthConfig(**rd)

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
            bitlinear_eps=float(m.get("bitlinear_eps", 1e-5)),
            dropout=dropout,
            use_recurrent_depth=rd_enabled,
            verifier_loss_weight=verifier_loss_weight,
            mod_moe=mod_moe_cfg,
            recurrent_depth=rec_cfg,
        )


@dataclass
class ViesiOutput:
    logits: torch.Tensor  # [B, T, V]
    loss: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    verifier_loss: Optional[torch.Tensor] = None
    carry_state: Optional[torch.Tensor] = None
    avg_loops: Optional[torch.Tensor] = None
    early_exit_rate: Optional[torch.Tensor] = None
    active_anchor_rate: Optional[torch.Tensor] = None
    mod_skip_rate: Optional[torch.Tensor] = None


class ViesiModel(nn.Module):
    """Full VIESI architecture combining Hybrid Backbone, MoD+MoE, and Recurrent Depth Loop."""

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
            dropout=config.dropout,
        )

        self.layers = nn.ModuleList()
        for idx in range(config.num_layers):
            is_attn = (
                config.attention_interval > 0
                and ((idx + 1) % config.attention_interval == 0)
            )
            self.layers.append(
                nn.ModuleDict(
                    {
                        "hybrid": HybridBlock(hb_cfg, use_attention=is_attn),
                        "mod_moe": MoDAndMoEBlock(config.mod_moe),
                    }
                )
            )

        self.recurrent_depth = (
            RecurrentHiddenSpaceDepthLoop(config.recurrent_depth)
            if config.use_recurrent_depth
            else None
        )

        self.final_norm = nn.RMSNorm(d)
        if config.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return F.linear(hidden, self.token_embedding.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        carry_state: Optional[torch.Tensor] = None,
        anchor_mask: Optional[torch.Tensor] = None,
    ) -> ViesiOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids [B, T], got {tuple(input_ids.shape)}")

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
        avg_skip_rate = (
            torch.stack(skip_rates).mean()
            if skip_rates
            else torch.zeros((), device=h.device, dtype=torch.float32)
        )

        verifier_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        next_carry: Optional[torch.Tensor] = None
        avg_loops = torch.zeros((), device=h.device, dtype=torch.float32)
        early_exit_rate = torch.zeros((), device=h.device, dtype=torch.float32)
        active_anchor_rate = torch.zeros((), device=h.device, dtype=torch.float32)

        if self.recurrent_depth is not None:
            rd_out: RecurrentDepthOutput = self.recurrent_depth(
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

        h_norm = self.final_norm(h)
        logits = self._project_logits(h_norm)

        total_loss: Optional[torch.Tensor] = None
        if labels is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
            total_loss = (
                ce_loss
                + avg_aux_loss.to(dtype=ce_loss.dtype)
                + self.config.verifier_loss_weight * verifier_loss.to(dtype=ce_loss.dtype)
            )

        return ViesiOutput(
            logits=logits,
            loss=total_loss,
            aux_loss=avg_aux_loss,
            verifier_loss=verifier_loss,
            carry_state=next_carry,
            avg_loops=avg_loops,
            early_exit_rate=early_exit_rate,
            active_anchor_rate=active_anchor_rate,
            mod_skip_rate=avg_skip_rate,
        )
