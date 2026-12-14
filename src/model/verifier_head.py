from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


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
