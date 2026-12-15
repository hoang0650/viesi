"""0.3.4: step-kernel layout, single conv, bounded long-context cache."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn.functional as F

from viesi.model import mamba2_block
from viesi.model.mamba2_block import (
    _causal_conv,
    _expand_mamba2_step_args,
    _note_step_failure,
    reset_ssm_backend_cache,
)
from viesi.model.viesi_model import ViesiConfig, ViesiModel


def _tiny() -> ViesiModel:
    cfg = ViesiConfig(
        vocab_size=40,
        hidden_dim=32,
        num_layers=3,
        attention_interval=2,
        sliding_window=8,
        latent_dim=8,
        num_heads=4,
        use_bitlinear=False,
        quantize_activations=False,
        use_recurrent_depth=False,
        ssm_impl="mamba2",
        ssm_d_state=4,
        ssm_expand=2,
        ssm_headdim=16,
        ssm_d_conv=4,
        use_mod=False,
        use_moe=False,
        prefill_chunk_size=16,
        static_kv_cache=True,
    )
    cfg.mod_moe.hidden_dim = 32
    cfg.mod_moe.expert_ffn_mult = 2.0
    return ViesiModel(cfg).eval()


def _cache_tensors(cache) -> list[torch.Tensor]:
    found: list[torch.Tensor] = []

    def visit(obj: object) -> None:
        if torch.is_tensor(obj):
            found.append(obj)
            return
        if isinstance(obj, (tuple, list)):
            for part in obj:
                visit(part)
            return
        for name in ("k", "v", "slots", "cache_pos", "cache_seqlens"):
            tensor = getattr(obj, name, None)
            if torch.is_tensor(tensor):
                found.append(tensor)

    for item in cache.hybrid:
        visit(item)
    return found


def test_mamba2_step_layouts() -> None:
    x = torch.zeros(2, 3, 4)
    dt = torch.zeros(2, 3)
    A = torch.zeros(3)
    B = torch.zeros(2, 5)
    C = torch.zeros(2, 5)
    D = torch.ones(3)
    dt_k, A_k, B_k, C_k, D_k, bias_k = _expand_mamba2_step_args(x, dt, A, B, C, D, 5, torch.zeros(3))
    assert dt_k.shape == (2, 3, 4)
    assert A_k.shape == (3, 4, 5)
    assert B_k.shape == (2, 1, 5)
    assert C_k.shape == (2, 1, 5)
    assert D_k.shape == (3, 4)
    assert bias_k.shape == (3, 4)
    assert dt_k.stride(-1) == 0 and bias_k.stride(-1) == 0
    assert A_k.stride(1) == 0 and A_k.stride(2) == 0


def test_step_failure_warns_once_and_strict_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIESI_SSM_STRICT", raising=False)
    reset_ssm_backend_cache()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _note_step_failure(ValueError("dt shape"))
        _note_step_failure(ValueError("dt shape"))
    assert len(caught) == 1
    monkeypatch.setenv("VIESI_SSM_STRICT", "1")
    with pytest.raises(RuntimeError):
        _note_step_failure(ValueError("dt shape"))


def test_fused_conv_does_not_also_run_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}
    real = F.conv1d

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr("viesi.model.mamba2_block.F.conv1d", wrapped)

    def fake_fused(x_t, weight, bias, state, width):
        y = x_t.transpose(1, 2)
        st = x_t.new_zeros(x_t.shape[0], x_t.shape[1], width - 1) if state is None else state
        return y, st

    monkeypatch.setattr("viesi.model.mamba2_block._causal_conv1d", fake_fused)
    x = torch.randn(2, 6, 8)
    _causal_conv(x, torch.randn(8, 1, 4), torch.randn(8), None, 4)
    assert calls["n"] == 0


def test_short_prefill_is_one_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny()
    calls = {"n": 0}
    original = model.forward

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "forward", wrapped)
    model.prefill(torch.randint(0, 40, (1, 16)), chunk_size=16, num_logits_to_keep=1)
    assert calls["n"] == 1
    calls["n"] = 0
    model.prefill(torch.randint(0, 40, (1, 40)), chunk_size=16, num_logits_to_keep=1)
    assert calls["n"] == 3


def test_long_prefill_cache_stays_bounded() -> None:
    torch.manual_seed(0)
    model = _tiny()
    short_ids = torch.randint(0, 40, (1, 32))
    long_ids = torch.randint(0, 40, (1, 256))
    with torch.inference_mode():
        short = model.prefill(short_ids, chunk_size=16, num_logits_to_keep=1)
        long = model.prefill(long_ids, chunk_size=16, num_logits_to_keep=1)
    assert short.logits.shape == (1, 1, 40)
    assert long.logits.shape == (1, 1, 40)
    short_bytes = sum(t.numel() * t.element_size() for t in _cache_tensors(short.cache))
    long_tensors = _cache_tensors(long.cache)
    long_bytes = sum(t.numel() * t.element_size() for t in long_tensors)
    assert long_bytes == short_bytes
    for tensor in long_tensors:
        assert 256 not in tensor.shape
    rings = [item for item in long.cache.hybrid if hasattr(item, "length")]
    assert rings and all(ring.length <= 8 and ring.k.shape[2] == 8 and ring.v.shape[2] == 8 for ring in rings)
    token = torch.zeros(1, 1, dtype=torch.long)
    with torch.inference_mode():
        stepped = model.decode_one_token(token, long.cache)
    assert stepped.cache is long.cache
    assert sum(t.numel() * t.element_size() for t in _cache_tensors(stepped.cache)) == long_bytes


def test_fast_e2_stays_near_fast_e1_params() -> None:
    e1 = ViesiModel(ViesiConfig.from_yaml("configs/fast_e1.yaml"))
    e2 = ViesiModel(ViesiConfig.from_yaml("configs/fast_e2.yaml"))
    n1 = sum(p.numel() for p in e1.parameters())
    n2 = sum(p.numel() for p in e2.parameters())
    bias = sum(p.numel() for name, p in e1.named_parameters() if name.endswith("dt_bias"))
    assert bias > 0
    assert n1 - bias == 138_852_768
    assert abs(n2 - n1) / n1 <= 0.02
    assert e2.config.ssm_d_state == 32
    assert e2.config.static_kv_cache is True
    assert e2.config.sliding_window == 512
    assert e2.config.prefill_chunk_size == 8192


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kernel_step_matches_pytorch_and_is_used() -> None:
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update  # noqa: F401
    except Exception:
        pytest.skip("mamba_ssm is not installed")
    from viesi.model.mamba2_block import _mamba_step, _negative_A, pytorch_ssd_step

    torch.manual_seed(0)
    batch, heads, headdim, d_state = 2, 4, 8, 4
    x = torch.randn(batch, heads, headdim, device="cuda")
    dt = torch.randn(batch, heads, device="cuda")
    A = torch.rand(heads, device="cuda") + 0.1
    B = torch.randn(batch, d_state, device="cuda")
    C = torch.randn(batch, d_state, device="cuda")
    D = torch.ones(heads, device="cuda")
    bias = torch.randn(heads, device="cuda") * 0.01
    state = torch.randn(batch, heads, headdim, d_state, device="cuda")
    y_ref, h_ref = pytorch_ssd_step(
        x, dt, A, B, C, D, state.clone(), dt_bias=bias, dt_softplus=True, inplace=False
    )
    reset_ssm_backend_cache()
    y_k, h_k = _mamba_step(x, dt, _negative_A(A), B, C, D, state.clone(), dt_bias=bias, dt_softplus=True)
    assert y_k is not None
    assert mamba2_block.STEP_KERNEL_HITS > 0
    assert torch.allclose(y_k, y_ref, rtol=1e-2, atol=1e-2)
    assert torch.allclose(h_k, h_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compiled_decode_recompiles_once() -> None:
    import torch._dynamo as dynamo

    dynamo.reset()
    dynamo.utils.counters.clear()
    torch.manual_seed(0)
    model = _tiny().cuda().eval()
    ids = torch.randint(0, 40, (1, 6), device="cuda")
    with torch.inference_mode():
        pre = model.prefill(ids, num_logits_to_keep=1)
        from viesi.model.viesi_model import mark_cache_static

        mark_cache_static(pre.cache)
        graphs = []
        options = torch._inductor.list_mode_options("reduce-overhead")

        def count_decode_graph(graph, inputs):
            # Inductor can compile helper graphs during the first invocation.
            # Count only graphs Dynamo sends for this decode entrypoint.
            graphs.append(graph)
            return torch._inductor.compile(graph, inputs, options=options)

        compiled = torch.compile(model.decode_one_token, backend=count_decode_graph, fullgraph=True)
        token = torch.argmax(pre.logits[:, -1, :], dim=-1, keepdim=True)
        for _ in range(4):
            out = compiled(token, pre.cache)
            token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    assert len(graphs) == 1
    assert sum(dynamo.utils.counters["graph_break"].values()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_uses_selective_state_update() -> None:
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update  # noqa: F401
    except Exception:
        pytest.skip("mamba_ssm is not installed")
    reset_ssm_backend_cache()
    model = _tiny().cuda()
    ids = torch.randint(0, 40, (2, 6), device="cuda")
    with torch.inference_mode():
        out = model.prefill(ids, num_logits_to_keep=1)
        model.decode_one_token(ids[:, :1], out.cache)
    assert mamba2_block.STEP_KERNEL_HITS > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compiled_decode_matches_eager() -> None:
    torch.manual_seed(0)
    model = _tiny().cuda().eval()
    ids = torch.randint(0, 40, (2, 8), device="cuda")
    with torch.inference_mode():
        pre_eager = model.prefill(ids, num_logits_to_keep=1)
        tok = torch.argmax(pre_eager.logits[:, -1, :], dim=-1, keepdim=True)
        eager = model.decode_one_token(tok, pre_eager.cache)
        pre = model.prefill(ids, num_logits_to_keep=1)
        from viesi.model.viesi_model import mark_cache_static

        mark_cache_static(pre.cache)
        compiled_fn = torch.compile(model.decode_one_token, mode="reduce-overhead")
        compiled = compiled_fn(tok, pre.cache)
    assert torch.allclose(compiled.logits, eager.logits, rtol=1e-4, atol=1e-4)
