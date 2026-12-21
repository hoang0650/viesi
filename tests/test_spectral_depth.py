from itertools import combinations
from math import gcd

import pytest
import torch

from viesi.model.coprime_memory import CausalSparseIndex, benchmark_index, prime_moduli
from viesi.model.recurrent_depth import RecurrentDepthConfig, RecurrentHiddenSpaceDepthLoop
from viesi.model.viesi_model import ViesiConfig, ViesiModel


def _loop(adaptive, dim=8, steps=4):
    return RecurrentHiddenSpaceDepthLoop(RecurrentDepthConfig(
        hidden_dim=dim, max_loops=steps, enable_contraction_exit=adaptive,
        enable_fixed_depth=not adaptive, contraction_threshold=0.9,
    ))


def test_contraction_compacts_rows_after_second_residual_and_honors_mask():
    calls = []

    class ProbeCell(torch.nn.Module):
        def forward(self, x, step):
            calls.append(x.shape[0])
            delta = torch.where(x[:, 0] < 0, 0.25 ** step, 1.0)
            return x + torch.stack((torch.zeros_like(delta), delta), dim=-1)

    depth = _loop(True, dim=2)
    depth.verifiable.cell = ProbeCell()
    hidden = torch.tensor([[[-1., 0.], [1., 0.], [2., 0.]]])
    out = depth(hidden, anchor_mask=torch.tensor([[True, True, False]]))
    assert calls == [2, 2, 1, 1]
    assert out.steps_by_token.tolist() == [[2, 4, 0]]
    assert out.hidden_states[0, :, 1].tolist() == [1.25, 4., 0.]
    assert out.avg_loops == 2 and out.early_exit_rate == 0.5
    assert out.flop_savings_fraction == 0.25

    calls.clear()
    out = depth(hidden, anchor_mask=torch.zeros(1, 3))
    assert not calls
    assert out.avg_loops == 0 and out.flop_savings_fraction == 0
    torch.testing.assert_close(out.hidden_states, hidden)


@pytest.mark.parametrize("adaptive", [True, False])
def test_token_depth_is_causal_differentiable_and_chunk_invariant(adaptive):
    torch.manual_seed(71)
    loop = _loop(adaptive)
    x = torch.randn(2, 7, 8, requires_grad=True)
    out = loop(x)
    prefix = loop(x[:, :4])
    torch.testing.assert_close(prefix.hidden_states, out.hidden_states[:, :4])
    torch.testing.assert_close(prefix.steps_by_token, out.steps_by_token[:, :4])
    out.hidden_states[:, :4].square().mean().backward()
    assert x.grad[:, 4:].count_nonzero() == 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in loop.parameters())
    assert loop.verifiable.cell.w_down.weight.grad.norm() > 0
    if not adaptive:
        assert out.avg_loops == 4 and out.flop_savings_fraction == 0


def test_depth_policies_share_weights_and_reproduce_fixed_until_eligible():
    fixed = _loop(False, steps=2)
    adaptive = _loop(True, steps=2)
    adaptive.load_state_dict(fixed.state_dict(), strict=True)
    x = torch.randn(2, 9, 8)
    assert torch.equal(adaptive(x).hidden_states, fixed(x).hidden_states)
    stalled = _loop(True)
    with torch.no_grad():
        stalled.verifiable.cell.w_down.weight.zero_()
    out = stalled(x)
    assert torch.equal(out.hidden_states, x)
    assert out.avg_loops == 2 and out.flop_savings_fraction == 0.5


@pytest.mark.parametrize("kwargs", [
    {"enable_fixed_depth": True}, {"enable_verifiable_depth": True},
    {"max_loops": 1}, {"contraction_threshold": 1.}, {"contraction_threshold": float("nan")},
])
def test_invalid_depth_policy_raises(kwargs):
    with pytest.raises(ValueError):
        RecurrentHiddenSpaceDepthLoop(RecurrentDepthConfig(8, enable_contraction_exit=True, **kwargs))


@torch.no_grad()
def test_config_roundtrip_and_cached_model_logits():
    active_keys = {"enable_contraction_exit", "enable_fixed_depth", "contraction_threshold"}
    assert not active_keys.intersection(ViesiConfig().to_dict()["recurrent_depth"])
    cfg = ViesiConfig(
        vocab_size=32, hidden_dim=16, num_layers=1, attention_interval=1, sliding_window=4,
        latent_dim=8, num_heads=2, use_mod=False, use_moe=False, use_bitlinear=False,
        quantize_activations=False, recurrent_depth=RecurrentDepthConfig(
            hidden_dim=16, max_loops=4, enable_contraction_exit=True, contraction_threshold=0.85,
        ),
    )
    restored = ViesiConfig.from_dict(cfg.to_dict())
    assert restored.recurrent_depth == cfg.recurrent_depth
    torch.manual_seed(55)
    model = ViesiModel(restored).eval()
    ids = torch.randint(0, 32, (1, 9))
    out = model(ids)
    chunked = model.prefill(ids[:, :-1], chunk_size=3, num_logits_to_keep=8)
    final = model.decode_one_token(ids[:, -1:], chunked.cache)
    torch.testing.assert_close(chunked.logits, out.logits[:, :-1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final.logits, out.logits[:, -1:], atol=1e-5, rtol=1e-5)
    assert 2 <= out.avg_loops <= 4


def test_prime_moduli_and_sparse_index_causality_eviction_and_latest_match():
    sizes = prime_moduli(10, 4)
    assert sizes == (11, 13, 17, 19)
    assert all(gcd(a, b) == 1 for a, b in combinations(sizes, 2))
    prefix = [7, 9, 7, 7, 8]
    for future in ([7, 7], [1, 3, 9]):
        index = CausalSparseIndex(use_prime_moduli=True)
        seen = [index.step(k) for k in prefix + future]
        assert seen[:len(prefix)] == [None, None, 0, 2, None]
        assert all(prev is None or prev < now for now, prev in enumerate(seen))
        assert index.lookup(20) is None
    index = CausalSparseIndex((2, 3))
    index.step(5)
    index.step(7)  # overwrites only one replica
    assert index.lookup(5) == 0
    index.step(11)  # joint collision evicts both
    assert index.lookup(5) is None and index.lookup(11) == 2
    with pytest.raises(ValueError):
        index.step(-1)
    assert index.position == 3


def test_sparse_index_benchmark_matches_budgets_and_excludes_false_hits():
    control, prime = benchmark_index(seed=44, count=512)
    assert control["slots"] == prime["slots"] == 508
    assert control["cache_bytes"] == prime["cache_bytes"] == 508 * 16
    for row in (control, prime):
        assert row["tokens_per_second"] > 0 and row["stream_tokens"] == 1024
        assert row["false_matches"] == 0
        assert 0 <= row["collisions"] < row["keys"]
        assert 0 < row["recall_exact"] <= row["recall_total"] == 512
