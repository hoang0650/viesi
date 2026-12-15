from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .verifier_head import StepVerifierHead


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
    enable_verifiable_depth: bool = False
    ponder_lambda: float = 0.5
    anchor_slots: int = 8
    enable_critical_line_prior: bool = False
    enable_gue_loss: bool = False
    enable_alignment_loss: bool = False


@dataclass
class RecurrentDepthOutput:
    hidden_states: torch.Tensor
    carry_state: torch.Tensor
    avg_loops: torch.Tensor
    early_exit_rate: torch.Tensor
    active_anchor_rate: torch.Tensor
    verifier_loss: torch.Tensor
    anchor_scores: Optional[torch.Tensor] = None
    alignment_score: Optional[torch.Tensor] = None
    trace_scores: Optional[torch.Tensor] = None
    reasoning_summary: Optional[torch.Tensor] = None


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
    """Recurrent latent refinement loop without host-device sync stalls."""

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
        self.verifiable = None
        if config.enable_verifiable_depth:
            from ..reasoning.verifiable import VerifiableDepth

            self.verifiable = VerifiableDepth(
                config.hidden_dim,
                max_steps=max(1, min(4, config.max_loops)),
                slots=config.anchor_slots,
                ponder_lambda=config.ponder_lambda,
                enable_critical_line_prior=config.enable_critical_line_prior,
                enable_gue_loss=config.enable_gue_loss,
                enable_alignment_loss=config.enable_alignment_loss,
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

    def _active_tokens(
        self,
        current: torch.Tensor,
        anchor_mask: Optional[torch.Tensor],
        anchor_score_cache: Optional[torch.Tensor],
        use_cache: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Pick anchor tokens. Scores stay on device; nothing is copied back per step."""
        if anchor_mask is not None:
            return anchor_mask.to(device=current.device, dtype=torch.bool), None
        rate = min(max(self.config.anchor_trigger_rate_target, 0.0), 1.0)
        batch, seq_len, _ = current.shape
        if rate <= 0.0:
            return torch.zeros((batch, seq_len), device=current.device, dtype=torch.bool), None
        if rate >= 1.0:
            return torch.ones((batch, seq_len), device=current.device, dtype=torch.bool), None
        scores = self.anchor_scorer(current).squeeze(-1)
        if anchor_score_cache is not None and anchor_score_cache.numel() > 0:
            all_scores = torch.cat((anchor_score_cache, scores), dim=1)
        else:
            all_scores = scores
        total = all_scores.shape[1]
        k = max(1, min(total, int(round(total * rate))))
        topk_idx = torch.topk(all_scores, k=k, dim=-1).indices
        offset = total - seq_len
        positions = torch.arange(seq_len, device=current.device) + offset
        active = (topk_idx.unsqueeze(-1) == positions.view(1, 1, -1)).any(dim=1)
        stored = all_scores.detach() if (use_cache or anchor_score_cache is not None) else None
        return active, stored

    def forward(
        self,
        hidden_states: torch.Tensor,
        carry_state: Optional[torch.Tensor] = None,
        anchor_mask: Optional[torch.Tensor] = None,
        h_anchor_ref: Optional[torch.Tensor] = None,
        anchor_score_cache: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> RecurrentDepthOutput:
        if self.verifiable is not None:
            statement = h_anchor_ref if h_anchor_ref is not None else hidden_states
            verified = self.verifiable(hidden_states, statement=statement)
            return RecurrentDepthOutput(
                hidden_states=verified.hidden_states.to(dtype=hidden_states.dtype),
                carry_state=verified.hidden_states.detach().to(dtype=hidden_states.dtype),
                avg_loops=verified.steps_executed,
                early_exit_rate=hidden_states.new_zeros(()),
                active_anchor_rate=hidden_states.new_zeros(()),
                verifier_loss=verified.loss,
                alignment_score=verified.alignment_score,
                trace_scores=verified.trace_scores,
                reasoning_summary=verified.summary,
            )
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        current = (
            0.5 * (hidden_states + carry_state.to(dtype=dtype))
            if carry_state is not None
            else hidden_states
        )
        anchor_ref = h_anchor_ref if h_anchor_ref is not None else hidden_states
        active_tokens, stored_scores = self._active_tokens(
            current, anchor_mask, anchor_score_cache, use_cache=use_cache
        )
        active_anchor_rate = active_tokens.float().mean()

        max_loops = max(1, self.config.max_loops)
        loops_executed = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
        exited = ~active_tokens
        total_verifier_loss = torch.zeros((), device=device, dtype=torch.float32)
        verifier_steps = 0

        for step_idx in range(max_loops):
            prev_state = current
            cell = self.cells[0] if self.config.shared_weights else self.cells[min(step_idx, len(self.cells) - 1)]
            candidate = cell(prev_state)
            active_f = (~exited).float()
            update_mask = active_f.unsqueeze(-1)
            next_state = torch.where(update_mask > 0.0, candidate, prev_state)
            loops_executed = loops_executed + active_f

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
            anchor_scores=stored_scores,
        )
