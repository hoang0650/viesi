from __future__ import annotations

import torch
from src.model.mod_moe import MoDAndMoEBlock, MoDAndMoEConfig
from src.model.recurrent_depth import RecurrentDepthConfig, RecurrentHiddenSpaceDepthLoop


def test_mod_and_moe_routing() -> None:
    cfg = MoDAndMoEConfig(hidden_dim=64, num_experts=4, top_k=2, mod_keep_ratio=0.5, use_bitlinear=True)
    block = MoDAndMoEBlock(cfg)
    x = torch.randn(2, 16, 64)
    out = block(x)
    assert out.hidden_states.shape == (2, 16, 64)
    assert 0.45 <= float(out.mod_skip_rate) <= 0.55
    assert torch.isclose(out.expert_load.sum(), torch.tensor(1.0), atol=1e-4)


def test_recurrent_depth_early_exit_and_carry_over() -> None:
    # Very high delta threshold forces early exit after 1 loop
    fast_exit_cfg = RecurrentDepthConfig(
        hidden_dim=64,
        max_loops=5,
        early_exit_delta_threshold=10.0,
        early_exit_consistency_threshold=0.0,
        anchor_trigger_rate_target=1.0,
        shared_weights=True,
        use_verifier=True,
    )
    loop = RecurrentHiddenSpaceDepthLoop(fast_exit_cfg)
    h = torch.randn(2, 8, 64)
    out = loop(h)
    assert out.hidden_states.shape == (2, 8, 64)
    assert out.carry_state.shape == (2, 8, 64)
    assert float(out.avg_loops) <= 1.5
    assert float(out.early_exit_rate) >= 0.99
