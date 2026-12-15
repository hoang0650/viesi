"""Stepwise latent refinement with a halting head and a statement anchor bank.

Untrained heads do not verify anything. The fixed-length loop is what training
and compiled inference use. ``infer_early`` is a separate path that may stop
before ``K_max``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .riemann_priors import critical_line_penalty, gue_log_gas_loss


@dataclass
class VerifiableOutput:
    hidden_states: torch.Tensor
    steps_executed: torch.Tensor
    alignment_score: torch.Tensor
    trace_scores: torch.Tensor
    summary: torch.Tensor
    loss: torch.Tensor


class RefinementCell(nn.Module):
    """RMSNorm, SwiGLU ``D -> 2D -> D``, a learned residual gate, and a step embedding."""

    def __init__(self, dim: int, n_steps: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.w_gate = nn.Linear(dim, dim * 2, bias=False)
        self.w_up = nn.Linear(dim, dim * 2, bias=False)
        self.w_down = nn.Linear(dim * 2, dim, bias=False)
        self.residual_gate = nn.Linear(dim, dim)
        self.step_emb = nn.Embedding(max(1, n_steps), dim)

    def forward(self, hidden: torch.Tensor, step_index: int) -> torch.Tensor:
        step = self.step_emb.weight[int(step_index)]
        worked = self.norm(hidden + step)
        mixed = F.silu(self.w_gate(worked)) * self.w_up(worked)
        update = self.w_down(mixed)
        gate = torch.sigmoid(self.residual_gate(worked))
        return hidden + gate * update


class StatementAnchorBank(nn.Module):
    """``M`` learned slots that pool a statement by cross-attention."""

    def __init__(self, dim: int, slots: int = 8) -> None:
        super().__init__()
        self.slots = nn.Parameter(torch.randn(slots, dim) * 0.02)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

    def pool(self, statement: torch.Tensor) -> torch.Tensor:
        """``statement`` is ``(batch, length, dim)``. Returns ``(batch, slots, dim)``."""
        query = self.q_proj(self.slots)
        key = self.k_proj(statement)
        value = self.v_proj(statement)
        scale = query.shape[-1] ** -0.5
        scores = torch.einsum("md,btd->bmt", query, key) * scale
        weight = torch.softmax(scores, dim=-1)
        pooled = torch.einsum("bmt,btd->bmd", weight, value)
        return pooled + self.slots.unsqueeze(0)

    def alignment(self, anchors: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Mean cosine between the pooled state and each slot. Shape ``(batch,)``."""
        pooled_state = F.normalize(state.mean(dim=1), dim=-1, eps=1e-6).unsqueeze(1)
        slots = F.normalize(anchors, dim=-1, eps=1e-6)
        return (slots * pooled_state).sum(dim=-1).mean(dim=-1)


class HaltingHead(nn.Module):
    """Scores a compressed step ``(u_k, d_k)`` plus one alignment feature."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        rank = max(1, dim // 4)
        self.w_u = nn.Linear(dim, rank, bias=False)
        self.w_d = nn.Linear(dim, rank, bias=False)
        self.out = nn.Linear(rank * 2 + 1, 2)

    def forward(self, hidden: torch.Tensor, previous: torch.Tensor, alignment: torch.Tensor) -> torch.Tensor:
        compressed_state = self.w_u(hidden)
        compressed_delta = self.w_d(hidden - previous)
        feature = alignment.reshape(hidden.shape[0], 1, 1).expand(-1, hidden.shape[1], 1)
        return self.out(torch.cat((compressed_state, compressed_delta, feature), dim=-1))


class VerifiableDepth(nn.Module):
    """Fixed ``K_max`` refinement with PonderNet halting.

    Training output is ``sum_k p_k h_k``. The loop always runs ``K_max`` steps so a
    batch can be compiled. ``infer_early`` is the optional early-exit path.
    """

    def __init__(
        self,
        dim: int,
        max_steps: int = 4,
        slots: int = 8,
        ponder_lambda: float = 0.5,
        min_steps: int = 1,
        enable_critical_line_prior: bool = False,
        enable_gue_loss: bool = False,
        enable_alignment_loss: bool = False,
    ) -> None:
        super().__init__()
        self.max_steps = max(1, int(max_steps))
        self.min_steps = max(1, int(min_steps))
        self.ponder_lambda = float(ponder_lambda)
        self.enable_critical_line_prior = enable_critical_line_prior
        self.enable_gue_loss = enable_gue_loss
        self.enable_alignment_loss = enable_alignment_loss
        self.cell = RefinementCell(dim, self.max_steps)
        self.anchors = StatementAnchorBank(dim, slots)
        self.halt_head = HaltingHead(dim)

    def _geometric_prior(self, steps: int, device, dtype) -> torch.Tensor:
        lam = hidden_lambda = torch.tensor(self.ponder_lambda, device=device, dtype=dtype)
        del hidden_lambda
        prior = []
        survival = torch.ones((), device=device, dtype=dtype)
        for _ in range(steps - 1):
            prior.append(lam * survival)
            survival = survival * (1.0 - lam)
        prior.append(survival)
        return torch.stack(prior, dim=0)

    def _one_step(self, hidden, previous, anchors, step_index: int):
        refined = self.cell(hidden, step_index)
        align = self.anchors.alignment(anchors, refined)
        logits = self.halt_head(refined, previous, align)
        halt = torch.sigmoid(logits[..., 0])
        progress = logits[..., 1]
        return refined, halt, progress, align

    def forward(
        self,
        hidden: torch.Tensor,
        statement: Optional[torch.Tensor] = None,
        negative_statement: Optional[torch.Tensor] = None,
    ) -> VerifiableOutput:
        statement = hidden if statement is None else statement
        anchors = self.anchors.pool(statement)
        previous = hidden
        current = hidden
        halt_probs = []
        progresses = []
        alignments = []
        states = []
        losses = []
        for step_index in range(self.max_steps):
            current, halt, progress, align = self._one_step(current, previous, anchors, step_index)
            halt_probs.append(halt.mean(dim=-1))
            progresses.append(progress.mean(dim=-1))
            alignments.append(align)
            states.append(current)
            if self.enable_critical_line_prior:
                delta = torch.linalg.vector_norm(current - previous, dim=-1).mean()
                losses.append(critical_line_penalty(delta, step_index))
            previous = current
        halt_stack = torch.stack(halt_probs, dim=0)
        survival = torch.ones(halt_stack.shape[1], device=hidden.device, dtype=halt_stack.dtype)
        weights = []
        for step_index in range(self.max_steps - 1):
            weights.append(halt_stack[step_index] * survival)
            survival = survival * (1.0 - halt_stack[step_index])
        weights.append(survival)
        weight = torch.stack(weights, dim=0)
        weight = weight / weight.sum(dim=0, keepdim=True).clamp_min(1e-6)
        mixed = hidden.new_zeros(hidden.shape)
        for step_index, state in enumerate(states):
            mixed = mixed + weight[step_index].view(-1, 1, 1) * state
        prior = self._geometric_prior(self.max_steps, hidden.device, weight.dtype)
        kl = (weight * (torch.log(weight.clamp_min(1e-6)) - torch.log(prior.view(-1, 1).clamp_min(1e-6)))).sum(dim=0).mean()
        loss = kl
        if losses:
            loss = loss + torch.stack(losses).mean()
        if self.training and self.enable_gue_loss:
            loss = loss + gue_log_gas_loss(anchors)
        alignment = torch.stack(alignments, dim=0).mean(dim=0)
        if self.training and self.enable_alignment_loss and negative_statement is not None:
            negative_anchors = self.anchors.pool(negative_statement)
            negative_alignment = self.anchors.alignment(negative_anchors, mixed)
            loss = loss + F.softplus(negative_alignment - alignment).mean()
        trace = torch.stack(
            (
                halt_stack.mean(dim=1),
                torch.stack(progresses, dim=0).mean(dim=1),
                torch.stack(alignments, dim=0).mean(dim=-1),
            ),
            dim=-1,
        )
        steps = weight.new_full((), float(self.max_steps))
        return VerifiableOutput(
            hidden_states=mixed,
            steps_executed=steps,
            alignment_score=alignment,
            trace_scores=trace,
            summary=anchors,
            loss=loss,
        )

    def infer_early(self, hidden: torch.Tensor, statement: Optional[torch.Tensor] = None, halt_at: float = 0.5) -> VerifiableOutput:
        """Stop at a step boundary once the mean halt score is high. Not the compiled loop."""
        statement = hidden if statement is None else statement
        anchors = self.anchors.pool(statement)
        previous = hidden
        current = hidden
        traces = []
        executed = 0
        alignment = hidden.new_zeros(hidden.shape[0])
        for step_index in range(self.max_steps):
            current, halt, progress, alignment = self._one_step(current, previous, anchors, step_index)
            executed += 1
            traces.append(
                torch.stack((halt.mean(dim=-1).mean(), progress.mean(), alignment.mean())).detach()
            )
            previous = current
            if executed >= self.min_steps and float(halt.detach().mean()) >= halt_at:
                break
        trace = torch.stack(traces, dim=0)
        return VerifiableOutput(
            hidden_states=current,
            steps_executed=hidden.new_full((), float(executed)),
            alignment_score=alignment,
            trace_scores=trace,
            summary=anchors,
            loss=hidden.new_zeros(()),
        )
