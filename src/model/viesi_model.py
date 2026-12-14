from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hybrid_block import HybridBlock, HybridBlockConfig
from .recurrent_depth import RecurrentDepthConfig, RecurrentDepthOutput, RecurrentHiddenSpaceDepthLoop


@dataclass
class ViesiConfig:
    vocab_size: int = 32768
    hidden_size: int = 512
    num_hidden_layers: int = 8
    num_heads: int = 8
    kv_latent_dim: int = 128
    intermediate_size: int = 1536
    num_experts: int = 4
    top_k: int = 2
    ssm_d_state: int = 64
    bit_mode: str = "1.58bit"
    max_loops: int = 2
    early_exit_delta_threshold: float = 0.015
    early_exit_consistency_threshold: float = 0.95
    anchor_trigger_rate_target: float = 0.35
    shared_weights: bool = True
    use_verifier: bool = True
    verifier_loss_weight: float = 0.05
    dropout: float = 0.0


@dataclass
class ViesiOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    depth_output: Optional[RecurrentDepthOutput]


class ViesiModel(nn.Module):
    """VIESI v0.3.1 modular hybrid model."""

    def __init__(self, config: ViesiConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        block_cfg = HybridBlockConfig(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            kv_latent_dim=config.kv_latent_dim,
            intermediate_size=config.intermediate_size,
            num_experts=config.num_experts,
            top_k=config.top_k,
            ssm_d_state=config.ssm_d_state,
            bit_mode=config.bit_mode,
            dropout=config.dropout,
        )
        self.layers = nn.ModuleList([HybridBlock(block_cfg) for _ in range(config.num_hidden_layers)])

        if config.max_loops > 0:
            depth_cfg = RecurrentDepthConfig(
                hidden_dim=config.hidden_size,
                max_loops=config.max_loops,
                early_exit_delta_threshold=config.early_exit_delta_threshold,
                early_exit_consistency_threshold=config.early_exit_consistency_threshold,
                anchor_trigger_rate_target=config.anchor_trigger_rate_target,
                shared_weights=config.shared_weights,
                use_verifier=config.use_verifier,
                dropout=config.dropout,
            )
            self.depth_loop: Optional[RecurrentHiddenSpaceDepthLoop] = RecurrentHiddenSpaceDepthLoop(depth_cfg)
        else:
            self.depth_loop = None

        self.norm = nn.RMSNorm(config.hidden_size) if hasattr(nn, "RMSNorm") else nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        carry_state: Optional[torch.Tensor] = None,
    ) -> ViesiOutput:
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)

        depth_out: Optional[RecurrentDepthOutput] = None
        if self.depth_loop is not None:
            depth_out = self.depth_loop(hidden, carry_state=carry_state)
            hidden = depth_out.hidden_states

        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            ce_loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), labels.reshape(-1))
            loss = ce_loss
            if depth_out is not None and self.config.use_verifier:
                loss = loss + self.config.verifier_loss_weight * depth_out.verifier_loss

        return ViesiOutput(logits=logits, loss=loss, depth_output=depth_out)
