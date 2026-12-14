from __future__ import annotations

import torch
from src.model.verifier_head import StepVerifierHead


def test_verifier_head_scores_and_loss() -> None:
    verifier = StepVerifierHead(hidden_dim=64, proj_dim=32)
    h_prev = torch.randn(2, 10, 64)
    h_curr = h_prev * 0.99 + 0.01 * torch.randn(2, 10, 64)
    h_anchor = h_prev.clone()

    out = verifier(h_curr=h_curr, h_prev=h_prev, h_anchor=h_anchor)
    assert out.consistency_score.shape == (2, 10, 1)
    assert out.drift_logit.shape == (2, 10, 1)
    assert out.state_delta_norm.shape == (2, 10, 1)
    assert torch.all((out.consistency_score >= 0.0) & (out.consistency_score <= 1.0))

    loss = StepVerifierHead.compute_consistency_loss(out)
    assert torch.isfinite(loss)
