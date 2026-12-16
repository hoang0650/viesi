"""Long-context MLA correctness, cache isolation and memory regressions."""
from __future__ import annotations

from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from viesi.model import global_mla
from viesi.model.global_mla import GlobalLatentCache, global_attention
from viesi.model.long_rope import LongRoPE
from viesi.model.viesi_model import ViesiClient, ViesiConfig, ViesiModel


def network(**kwargs):
    cfg = ViesiConfig(vocab_size=64, hidden_dim=64, num_layers=2, attention_interval=1,
                      num_heads=4, latent_dim=32, sliding_window=9, use_bitlinear=False,
                      use_recurrent_depth=False, use_mod=False, use_moe=False,
                      static_kv_cache=True, global_mla_layer_indices=(1,),
                      attention_qk_norm=True, **kwargs)
    return ViesiModel(cfg).eval()


def reference(layer, q, latent):
    batch, length = latent.shape[:2]
    k = layer.rotate(layer._keys(latent, batch, length), 0)
    v = layer._shape(layer.v_up(latent), batch, length)
    return F.scaled_dot_product_attention(
        layer.rotate(q, 0).float(), k.float(), v.float(), is_causal=True
    )


@pytest.mark.parametrize("fallback", [False, True])
@torch.inference_mode()
def test_bf16_paged_attention_matches_dense_reference(monkeypatch, fallback):
    torch.manual_seed(137)
    monkeypatch.setattr(GlobalLatentCache, "page_size", 17)
    monkeypatch.setattr(global_mla, "_FLASH_TILE", 64)
    if fallback:
        monkeypatch.setattr(global_mla, "_flash_kernel", lambda q: None)
    layer = network(long_context_rope=True).bfloat16().layers[1]["hybrid"].core
    q = torch.randn(2, 4, 341, 16, dtype=torch.bfloat16)
    latent = torch.randn(2, 341, 32, dtype=torch.bfloat16) * 0.5
    expected = reference(layer, q, latent)
    cache, parts = None, []
    for start, end in [(0, 145), (145, 340), (340, 341)]:
        part, cache = global_attention(layer, q[:, :, start:end], latent[:, start:end], cache, True)
        parts.append(part)
    torch.testing.assert_close(torch.cat(parts, dim=2).float(), expected, rtol=0, atol=0.009)
    assert cache.length == 341


def test_global_attention_backward_matches_reference(monkeypatch):
    torch.manual_seed(241)
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 7)
    monkeypatch.setattr(global_mla, "_KEY_TILE", 12)
    layer = network(long_context_rope=True).train().layers[1]["hybrid"].core
    q = torch.randn(1, 4, 37, 16, requires_grad=True)
    latent = torch.randn(1, 37, 32, requires_grad=True)
    expected = reference(layer, q, latent)
    out, _ = global_attention(layer, q, latent, None, False)
    inputs = (q, latent, layer.k_up.weight, layer.v_up.weight)
    direction = torch.randn_like(expected)
    actual_grad = torch.autograd.grad(out, inputs, direction)
    expected_grad = torch.autograd.grad(expected, inputs, direction)
    torch.testing.assert_close(out, expected, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(actual_grad, expected_grad, atol=4e-5, rtol=4e-5)


@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="Requires E4M3FN")
@torch.inference_mode()
def test_fp8_cache_scale_storage_fork_and_decode(monkeypatch):
    torch.manual_seed(82)
    monkeypatch.setattr(GlobalLatentCache, "page_size", 11)
    latent = torch.randn(2, 48, 512, dtype=torch.bfloat16)
    latent[:, 0] = 0
    cache = GlobalLatentCache(dtype="fp8")
    cache.append(latent[:, :19])
    old = cache.fork()
    cache.append(latent[:, 19:])
    assert all(x.dtype == torch.float8_e4m3fn for x in cache.pages)
    assert sum(t.numel() * t.element_size() for t in cache.pages + cache.scales) < 0.51 * latent.nbytes
    restored = torch.cat(list(cache.blocks(latent.dtype, 22)), 1)
    saved = torch.cat(list(old.blocks(latent.dtype, 22)), 1)
    assert old.length == 19 and torch.equal(saved, restored[:, :19])
    assert (restored.float() - latent.float()).norm() < 0.04 * latent.float().norm()
    assert torch.equal(restored[:, 0], latent[:, 0])

    net = network(long_context_rope=True, global_kv_dtype="fp8")
    prefix = net.prefill(torch.arange(27)[None], chunk_size=8)
    result = net.decode_one_token(torch.tensor([[27]]), prefix.cache)
    assert result.cache.hybrid[1].dtype == "fp8"
    assert result.cache.hybrid[0].k.dtype == torch.float32
    assert torch.isfinite(result.logits).all()


@torch.inference_mode()
def test_rotary_global_only_scaling_checkpoint_and_resumed_prefill():
    torch.manual_seed(57)
    net = network()
    legacy = net.state_dict()
    assert all(layer["hybrid"].core.rotary is None for layer in net.layers)
    net.configure_long_context(long_context_rope=True)
    net.load_state_dict(legacy, strict=True)
    cfg = ViesiConfig.from_dict({"model": asdict(net.config)})
    assert cfg.long_context_rope and cfg.yarn_factor == 32 and cfg.global_rope_theta == 25e6
    local, global_layer = (layer["hybrid"].core for layer in net.layers)
    assert local.rotary == LongRoPE(1e6)
    assert global_layer.rotary == LongRoPE(25e6, 32)
    ids = torch.arange(49)[None]
    expected = net(ids).logits[:, -1]
    cache = net.prefill(ids[:, :27], chunk_size=11).cache
    cache = net.prefill(ids[:, 27:-1], chunk_size=7, cache=cache).cache
    last = net.decode_one_token(ids[:, -1:], cache).logits[:, -1]
    torch.testing.assert_close(last, expected, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="YaRN"):
        net.configure_long_context(yarn_factor=0.5)
    assert net.config.yarn_factor == 32


def test_client_round_trips_mamba_mlp_and_long_context(tmp_path):
    torch.manual_seed(73)
    cfg = ViesiConfig(
        vocab_size=64, hidden_dim=32, num_layers=36, intermediate_size=96,
        attention_interval=9, global_mla_layer_indices=(17, 35), num_heads=4,
        latent_dim=16, sliding_window=9, attention_qk_norm=True, rms_norm_eps=1e-6,
        tie_embeddings=False, static_kv_cache=True, prefill_chunk_size=7,
        ssm_impl="mamba2", ssm_expand=1, ssm_d_state=8, ssm_d_conv=3, ssm_headdim=8,
        use_bitlinear=False, quantize_activations=False, use_mod=False, use_moe=False,
        use_recurrent_depth=False, long_context_rope=True, global_kv_dtype="native",
        global_rope_theta=20e6, yarn_factor=16, yarn_original_context=65536,
    )
    original = ViesiClient.from_config(cfg, device="cpu")
    original.save_checkpoint(tmp_path)
    loaded = ViesiClient.load_checkpoint(tmp_path, device="cpu")
    assert loaded.model.config == cfg
    ids = torch.arange(18)[None]
    with torch.inference_mode():
        torch.testing.assert_close(
            original.model.prefill(ids).logits, loaded.model.prefill(ids).logits
        )


def test_yarn_wavelength_bands_and_million_token_positions():
    rope = LongRoPE(25e6, 32)
    inv = rope.inverse_frequencies(128, "cpu")
    base = LongRoPE(25e6).inverse_frequencies(128, "cpu")
    ratio = inv / base
    assert ratio[0] == 1 and ratio[-1] == 1 / 32
    assert torch.all(inv.diff() < 0) and torch.all(ratio.diff() <= 1e-6)
    assert torch.count_nonzero((ratio < 1) & (ratio > 1 / 32)) > 4
    # Sweep the entire range in bounded chunks without building a 1M table.
    for start in range(0, 2**20, 8192):
        positions = torch.arange(start, start + 8192, dtype=torch.float32)
        assert torch.isfinite((positions[:, None] * inv).cos()).all()
    x = torch.randn(1, 2, 128, 128, dtype=torch.bfloat16)
    rotated = rope(x, 2**20 - 128)
    assert torch.isfinite(rotated).all()
    torch.testing.assert_close(rotated[:, :, -1:], rope(x[:, :, -1:], 2**20 - 1))


@torch.inference_mode()
def test_cpu_peak_tensor_memory_against_dense_bf16(monkeypatch):
    # Compare actual live PyTorch allocations in the same process. Exclude
    # inputs and weights from both measurements, as in the CUDA test below.
    if not getattr(torch.profiler, "kineto_available", lambda: False)():
        pytest.skip("CPU allocation recording requires Kineto")
    layer = network(long_context_rope=True).bfloat16().layers[1]["hybrid"].core
    q = torch.randn(1, 4, 2048, 16, dtype=torch.bfloat16)
    latent = torch.randn(1, 2048, 32, dtype=torch.bfloat16) * 0.5
    monkeypatch.setattr(global_mla, "_FLASH_TILE", 512)

    def peak(fn):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    profile_memory=True) as trace:
            result = fn()
        events = [e for e in trace.profiler.kineto_results.events() if e.name() == "[memory]"]
        live = maximum = 0
        for event in sorted(events, key=lambda e: e.start_ns() if hasattr(e, "start_ns") else e.start_us()):
            live += event.nbytes()
            maximum = max(maximum, live)
        assert maximum > 0
        return result, maximum

    def dense():
        k = layer.rotate(layer._keys(latent, 1, 2048), 0)
        v = layer._shape(layer.v_up(latent), 1, 2048)
        scores = layer.rotate(q, 0) @ k.transpose(-2, -1) * (q.shape[-1] ** -0.5)
        scores.masked_fill_(torch.ones(2048, 2048, dtype=torch.bool).triu(1), -torch.inf)
        return scores.softmax(-1) @ v

    dense_out, dense_peak = peak(dense)
    tiled_out, tiled_peak = peak(lambda: global_attention(layer, q, latent, None, False)[0])
    print(f"CPU peak tensor bytes: tiled={tiled_peak:,}, dense={dense_peak:,}")
    assert torch.isfinite(tiled_out).all() and torch.isfinite(dense_out).all()
    assert tiled_peak < dense_peak / 2, (tiled_peak, dense_peak)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA allocator statistics")
@torch.inference_mode()
def test_cuda_peak_below_dense_scores_and_bf16_parity():
    torch.manual_seed(213)
    layer = network(long_context_rope=True).to("cuda", torch.bfloat16).layers[1]["hybrid"].core
    q = torch.randn(1, 4, 4096, 16, device="cuda", dtype=torch.bfloat16)
    latent = torch.randn(1, 4096, 32, device="cuda", dtype=torch.bfloat16) * 0.5
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    prefix, cache = global_attention(layer, q[:, :, :2048], latent[:, :2048], None, True)
    tail, _ = global_attention(layer, q[:, :, 2048:], latent[:, 2048:], cache, True)
    peak = torch.cuda.max_memory_allocated() - start
    # A lower bound on a dense implementation, before mask and softmax buffers.
    assert peak < (4 * 4096**2 * q.element_size()) // 2
    expected = reference(layer, q, latent)
    torch.testing.assert_close(torch.cat((prefix, tail), dim=2).float(), expected, rtol=0, atol=0.009)
