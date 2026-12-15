"""0.3.5 verifiable depth and Riemann-hypothesis-inspired priors."""

from __future__ import annotations

import torch

from viesi.model.mamba2_block import Mamba2Block, _expand_mamba2_step_args
from viesi.model.recurrent_depth import RecurrentDepthConfig, RecurrentHiddenSpaceDepthLoop
from viesi.model.viesi_model import ViesiConfig, ViesiModel
from viesi.reasoning.riemann_priors import (
    gue_log_gas_loss,
    init_mamba2_zeta_,
    zeta_rope_inv_freq,
)
from viesi.reasoning.verifiable import VerifiableDepth


def test_step_dt_bias_layout_is_stride0() -> None:
    x = torch.zeros(2, 3, 4)
    dt = torch.zeros(2, 3)
    bias = torch.arange(3, dtype=torch.float32)
    dt_k, a_k, b_k, c_k, d_k, bias_k = _expand_mamba2_step_args(
        x, dt, torch.zeros(3), torch.zeros(2, 5), torch.zeros(2, 5), torch.ones(3), 5, bias
    )
    assert dt_k.shape == x.shape
    assert a_k.shape == (3, 4, 5)
    assert b_k.shape == (2, 1, 5) and c_k.shape == b_k.shape
    assert d_k.shape == (3, 4)
    assert bias_k.shape == (3, 4)
    assert dt_k.stride(-1) == 0 and bias_k.stride(-1) == 0 and a_k.stride(-1) == 0


def test_missing_dt_bias_loads_from_default() -> None:
    block = Mamba2Block(16, d_state=4, headdim=8, use_bitlinear=False, quantize_activations=False)
    state = {k: v.clone() for k, v in block.state_dict().items() if k != "dt_bias"}
    block.load_state_dict(state)
    assert block.dt_bias.shape == (block.nheads,)


def test_verifiable_depth_off_adds_no_module() -> None:
    cfg = RecurrentDepthConfig(hidden_dim=32, max_loops=3, use_verifier=False, anchor_trigger_rate_target=1.0)
    loop = RecurrentHiddenSpaceDepthLoop(cfg)
    assert loop.verifiable is None
    hidden = torch.randn(2, 4, 32)
    out = loop(hidden)
    assert out.alignment_score is None
    assert out.trace_scores is None
    assert out.hidden_states.shape == hidden.shape


def test_verifiable_depth_shapes_grads_and_early_exit() -> None:
    torch.manual_seed(0)
    depth = VerifiableDepth(32, max_steps=4, slots=8, ponder_lambda=0.5, min_steps=1)
    hidden = torch.randn(2, 5, 32, requires_grad=True)
    out = depth(hidden)
    assert out.hidden_states.shape == hidden.shape
    assert out.trace_scores.shape[0] <= 4
    assert out.trace_scores.shape[-1] == 3
    assert out.summary.shape == (2, 8, 32)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    with torch.no_grad():
        depth.halt_head.out.weight.data.zero_()
        depth.halt_head.out.bias.data.zero_()
        depth.halt_head.out.bias.data[0] = 8.0
        early = depth.infer_early(hidden.detach(), halt_at=0.5)
    assert int(early.steps_executed) < 4
    assert early.trace_scores.shape[0] == int(early.steps_executed)
    assert early.summary.shape[1] == 8


def test_alignment_loss_and_gue_are_finite() -> None:
    torch.manual_seed(1)
    depth = VerifiableDepth(
        16, max_steps=3, slots=4, enable_alignment_loss=True, enable_gue_loss=True, enable_critical_line_prior=True
    )
    depth.train()
    hidden = torch.randn(2, 3, 16)
    negative = torch.randn(2, 3, 16)
    out = depth(hidden, statement=hidden, negative_statement=negative)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    features = torch.randn(6, 8, requires_grad=True)
    penalty = gue_log_gas_loss(features)
    assert torch.isfinite(penalty)
    penalty.backward()


def test_zeta_priors_shapes_and_init() -> None:
    inv = zeta_rope_inv_freq(32)
    assert inv.shape == (16,)
    assert torch.isfinite(inv).all()
    block = Mamba2Block(16, d_state=4, headdim=8, use_bitlinear=False, quantize_activations=False)
    before = block.A_log.detach().clone()
    init_mamba2_zeta_(block)
    assert block.A_log.shape == before.shape
    assert not torch.equal(block.A_log, before)
    assert torch.isfinite(block.dt_bias).all()


def test_fast_model_flag_off_has_no_verifiable_params() -> None:
    cfg = ViesiConfig(
        vocab_size=32,
        hidden_dim=16,
        num_layers=2,
        attention_interval=2,
        sliding_window=4,
        latent_dim=4,
        num_heads=4,
        use_bitlinear=False,
        quantize_activations=False,
        use_recurrent_depth=True,
        use_mod=False,
        use_moe=False,
        ssm_impl="diagonal",
    )
    cfg.recurrent_depth.max_loops = 2
    cfg.recurrent_depth.use_verifier = False
    cfg.recurrent_depth.anchor_trigger_rate_target = 1.0
    model = ViesiModel(cfg)
    names = [name for name, _ in model.named_parameters()]
    assert not any("verifiable" in name for name in names)
    logits = model(torch.randint(0, 32, (1, 4))).logits
    assert logits.shape[0] == 1 and logits.shape[-1] == 32
