"""Projected KV, one-shot prefill, and full-graph decode regression tests."""
from __future__ import annotations

import pytest
import torch

from viesi.model.attention_cache import AttnRing
from viesi.model.viesi_model import ViesiConfig, ViesiModel, compile_decode_step, mark_cache_static


def _model(device="cpu", dtype=torch.float32, window=8):
    torch.manual_seed(38)
    return ViesiModel(ViesiConfig(
        vocab_size=64, hidden_dim=64, num_layers=2, attention_interval=2,
        sliding_window=window, latent_dim=8, num_heads=4, use_bitlinear=False,
        use_recurrent_depth=False, use_mod=False, use_moe=False, static_kv_cache=True,
        ssm_impl="mamba2", ssm_d_state=16, ssm_d_conv=4, ssm_headdim=16,
    )).to(device=device, dtype=dtype).eval()


def _ring(cache):
    return next(layer for layer in cache.hybrid if isinstance(layer, AttnRing))


@pytest.mark.parametrize("length", [1, 5, 8, 9, 29])
def test_projected_ring_matches_uncached_across_wrap(length):
    model = _model()
    ids = torch.randint(0, 64, (2, length + 11))
    with torch.inference_mode():
        initial = model.prefill(ids[:, :length])
        ring = _ring(initial.cache)
        assert ring.k.shape == ring.v.shape == (2, 4, 8, 16)
        assert ring.k.transpose(1, 2).is_contiguous()
        assert ring.cache_seqlens.dtype == torch.int32
        tensors = (ring.k, ring.v, ring.cache_pos, ring.cache_seqlens, ring.slots)
        addresses = tuple(t.data_ptr() for t in tensors)
        for idx in range(length, length + 11):
            cached = model.decode_one_token(ids[:, idx:idx + 1], initial.cache)
            full = model(ids[:, :idx + 1], num_logits_to_keep=1)
            torch.testing.assert_close(cached.logits, full.logits, atol=3e-5, rtol=3e-5)
            assert ring.cache_seqlens.tolist() == [min(idx + 1, 8)] * 2
        assert addresses == tuple(t.data_ptr() for t in tensors)
        assert ring.cache_pos.tolist() == [length + 11]


def test_decode_projects_only_new_token_and_prefill_projects_last_logits(monkeypatch):
    model = _model()
    core = model.layers[-1]["hybrid"].core
    sizes = {"q_kv": [], "k_up": [], "v_up": [], "norm": []}
    for key in ("q_kv", "k_up", "v_up"):
        getattr(core, key).register_forward_pre_hook(
            lambda mod, inp, key=key: sizes[key].append(inp[0].shape[1])
        )
    model.final_norm.register_forward_pre_hook(
        lambda mod, inp: sizes["norm"].append(inp[0].shape[1])
    )
    writes = []
    real_write = AttnRing.write_tail

    def write(ring, k, v, start):
        writes.append((k.shape[2], start))
        return real_write(ring, k, v, start)

    monkeypatch.setattr(AttnRing, "write_tail", write)
    ids = torch.randint(0, 64, (1, 20))
    with torch.inference_mode():
        pre = model.prefill(ids)
        model.decode_one_token(ids[:, :1], pre.cache)
    assert sizes == {"q_kv": [20, 1], "k_up": [20, 1], "v_up": [20, 1], "norm": [1, 1]}
    assert writes == [(20, 0)]
    assert ViesiConfig().prefill_chunk_size == 8192
    assert ViesiConfig.from_dict({"model": {"chunk_size": 32}}).prefill_chunk_size == 32


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize(("seed", "length", "chunk_size"), [(0, 58, 11), (19, 130, 64)])
def test_bf16_single_shot_chunked_and_continuation_parity(device, seed, length, chunk_size):
    model = _model(device, torch.bfloat16)
    # Use the standard small-normal embedding scale of a language-model
    # initialization, not nn.Embedding's unit-normal smoke-test weights.
    # This weight is tied to lm_head; unit-normal weights amplify normal bf16
    # scan regrouping error into large synthetic logit differences.
    rng = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        model.token_embedding.weight.normal_(mean=0.0, std=0.02, generator=rng)
    ids = torch.randint(0, 64, (2, length), device=device, generator=rng)
    with torch.inference_mode():
        full = model.prefill(ids[:, :-1])
        chunked = model.prefill(ids[:, :-1], chunk_size=chunk_size)
        assert full.logits.dtype == torch.bfloat16
        assert full.logits.float().std() > 0.05
        torch.testing.assert_close(full.logits, chunked.logits, atol=1e-2, rtol=1e-2)
        for a, b in zip(full.cache.hybrid, chunked.cache.hybrid):
            if isinstance(a, AttnRing):
                torch.testing.assert_close(a.k, b.k, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(a.v, b.v, atol=1e-2, rtol=1e-2)
            else:
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y, atol=1e-2, rtol=1e-2)
        full_next = model.decode_one_token(ids[:, -1:], full.cache)
        chunk_next = model.decode_one_token(ids[:, -1:], chunked.cache)
        torch.testing.assert_close(full_next.logits, chunk_next.logits, atol=1e-2, rtol=1e-2)


def test_cpu_fullgraph_uses_one_graph_through_ring_wrap():
    import torch._dynamo as dynamo

    dynamo.reset()
    graphs = []

    def count(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    model = _model()
    ids = torch.randint(0, 64, (1, 15))
    with torch.inference_mode():
        cache = model.prefill(ids[:, :3]).cache
        eager_cache = model.prefill(ids[:, :3]).cache
        mark_cache_static(cache)
        compiled = torch.compile(model.decode_one_token, backend=count, fullgraph=True)
        for i in range(3, ids.shape[1]):
            token = ids[:, i:i + 1].contiguous()
            got = compiled(token, cache).logits
            expected = model.decode_one_token(token, eager_cache).logits
            torch.testing.assert_close(got, expected)
    assert len(graphs) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_flash_decode_fullgraph_through_ring_wrap():
    from viesi.model import attention_cache
    import torch._dynamo as dynamo

    if attention_cache._flash_kvcache is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("FlashAttention 2 on Ampere or later required")
    dynamo.reset()
    dynamo.utils.counters.clear()
    model = _model("cuda", torch.bfloat16)
    ids = torch.randint(0, 64, (2, 16), device="cuda")
    with torch.inference_mode():
        cache = model.prefill(ids[:, :3]).cache
        ref = model.prefill(ids[:, :3]).cache
        assert _ring(cache).use_flash
        _ring(ref).use_flash = False
        mark_cache_static(cache)
        token = ids[:, :1].clone(memory_format=torch.contiguous_format)
        torch._dynamo.mark_static_address(token)
        compiled = compile_decode_step(model.decode_one_token, preserve_bf16_rounding=True)
        for i in range(3, ids.shape[1]):
            token.copy_(ids[:, i:i + 1])
            torch.compiler.cudagraph_mark_step_begin()
            got = compiled(token, cache).logits.clone()
            expected = model.decode_one_token(token, ref).logits
            torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)
    assert dynamo.utils.counters["stats"]["unique_graphs"] == 1
    assert sum(dynamo.utils.counters["graph_break"].values()) == 0


@pytest.mark.parametrize("prefix", [2, 9, 24])
@pytest.mark.parametrize("zeta", [False, True])
def test_resume_prefill_without_device_scalar(prefix, zeta):
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoScalarRead(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is not torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    model = _model()
    model.layers[-1]["hybrid"].core.zeta_rope = zeta
    ids = torch.randint(0, 64, (2, prefix + 21))
    with torch.inference_mode():
        cache = model.prefill(ids[:, :prefix]).cache
        model.decode_one_token(ids[:, prefix:prefix + 1], cache)
        with NoScalarRead():
            got = model.prefill(ids[:, prefix + 1:-1], cache=cache, chunk_size=6)
            next_token = model.decode_one_token(ids[:, -1:], got.cache)
        reference = model(ids[:, :-1], num_logits_to_keep=1)
        next_ref = model(ids, num_logits_to_keep=1)
        torch.testing.assert_close(got.logits, reference.logits, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(next_token.logits, next_ref.logits, atol=3e-5, rtol=3e-5)
