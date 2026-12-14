"""Numeric contracts for the 0.3.1 scan and the decode cache."""

from __future__ import annotations

import torch

from viesi.model.bitlinear import pack_ternary_weights, unpack_ternary_weights
from viesi.model.hybrid_block import HybridBlock, HybridBlockConfig
from viesi.model.mod_moe import MoDAndMoEBlock, MoDAndMoEConfig, grouped_expert_forward
from viesi.model.ssm_kernel import parallel_ssm_scan, sequential_ssm_scan
from viesi.model.viesi_model import ViesiConfig, ViesiModel


def test_parallel_scan_matches_sequential_and_carries_state() -> None:
    torch.manual_seed(0)
    for length in (7, 40, 300):
        alpha = torch.empty(2, length, 16).uniform_(0.2, 0.999)
        bu = torch.randn(2, length, 16)
        ref = sequential_ssm_scan(alpha, bu)
        got = parallel_ssm_scan(alpha, bu, chunk_size=64)
        assert torch.allclose(got, ref, rtol=1e-4, atol=1e-5), length
        state = sequential_ssm_scan(alpha[:, : length // 2], bu[:, : length // 2])[:, -1]
        cont = sequential_ssm_scan(alpha[:, length // 2 :], bu[:, length // 2 :], state)
        fast = parallel_ssm_scan(alpha[:, length // 2 :], bu[:, length // 2 :], state, chunk_size=32)
        assert torch.allclose(fast, cont, rtol=1e-4, atol=1e-5)

    alpha = torch.rand(2, 24, 8, requires_grad=True)
    bu = torch.randn(2, 24, 8, requires_grad=True)
    parallel_ssm_scan(alpha, bu, chunk_size=8).sum().backward()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all()
    assert bu.grad is not None and torch.isfinite(bu.grad).all()


def test_pack_roundtrip_and_eval_cache_matches_eager() -> None:
    weight = torch.tensor([[-1.0, 0.0, 1.0, 1.0, -1.0], [0.0, 1.0, 0.0, -1.0, 1.0]])
    packed = pack_ternary_weights(weight)
    unpacked = unpack_ternary_weights(packed, weight.shape[1], torch.float32)
    assert torch.equal(unpacked, weight)

    from viesi.model.bitlinear import BitLinear

    eager = BitLinear(17, 8, bias=True, bit_mode="1.58bit", use_packed_inference=False).eval()
    cached = BitLinear(17, 8, bias=True, bit_mode="1.58bit", use_packed_inference=True)
    cached.load_state_dict(eager.state_dict())
    cached.eval()
    x = torch.randn(3, 5, 17)
    with torch.no_grad():
        a = eager(x)
        b = cached(x)
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-5)


def test_grouped_moe_matches_reference_loop() -> None:
    torch.manual_seed(1)
    cfg = MoDAndMoEConfig(hidden_dim=16, num_experts=4, top_k=2, mod_keep_ratio=0.5, use_bitlinear=False)
    block = MoDAndMoEBlock(cfg).eval()
    flat = torch.randn(12, 16)
    probs = torch.softmax(torch.randn(12, 4), dim=-1)
    weights, experts = torch.topk(probs, k=2, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    got, counts = grouped_expert_forward(block.experts, flat, weights, experts)
    ref = torch.zeros_like(flat)
    ref_counts = torch.zeros(4)
    with torch.no_grad():
        for e_idx, expert in enumerate(block.experts):
            matches = experts == e_idx
            token_mask = matches.any(dim=-1)
            if not bool(token_mask.any()):
                continue
            w = (weights * matches.to(weights.dtype)).sum(dim=-1, keepdim=True)[token_mask]
            ref[token_mask] = ref[token_mask] + expert(flat[token_mask]) * w
            ref_counts[e_idx] = token_mask.float().sum()
    assert torch.allclose(got, ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(counts, ref_counts)


def _tiny_config(**overrides) -> ViesiConfig:
    cfg = ViesiConfig(
        vocab_size=40,
        hidden_dim=32,
        num_layers=3,
        attention_interval=2,
        sliding_window=4,
        latent_dim=8,
        num_heads=4,
        use_bitlinear=True,
        use_recurrent_depth=True,
    )
    cfg.mod_moe.num_experts = 2
    cfg.mod_moe.top_k = 1
    cfg.mod_moe.mod_keep_ratio = 1.0
    cfg.mod_moe.hidden_dim = 32
    cfg.recurrent_depth.hidden_dim = 32
    cfg.recurrent_depth.max_loops = 2
    cfg.recurrent_depth.anchor_trigger_rate_target = 1.0
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_cached_decode_matches_full_forward_logits() -> None:
    torch.manual_seed(2)
    model = ViesiModel(_tiny_config()).eval()
    ids = torch.randint(0, 40, (2, 9))
    with torch.inference_mode():
        full = model(ids).logits
        step = model(ids[:, :1], use_cache=True)
        for t in range(1, ids.shape[1]):
            step = model(ids[:, t : t + 1], cache=step.cache, use_cache=True)
            assert torch.allclose(step.logits[:, -1], full[:, t], rtol=1e-4, atol=1e-4)


def test_attention_and_ssm_cache_match_full_sequence() -> None:
    torch.manual_seed(3)
    cfg = HybridBlockConfig(hidden_dim=32, sliding_window=5, latent_dim=8, num_heads=4, use_bitlinear=False)
    ssm = HybridBlock(cfg, use_attention=False).eval()
    attn = HybridBlock(cfg, use_attention=True).eval()
    x = torch.randn(2, 11, 32)
    with torch.inference_mode():
        for block in (ssm, attn):
            full = block(x)
            y, state = block(x[:, :1], use_cache=True)
            pieces = [y]
            for t in range(1, x.shape[1]):
                y, state = block(x[:, t : t + 1], cache=state, use_cache=True)
                pieces.append(y)
            stepped = torch.cat(pieces, dim=1)
            assert torch.allclose(stepped, full, rtol=1e-4, atol=1e-4)
