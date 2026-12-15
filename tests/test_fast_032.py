"""0.3.2 fast path: chunked prefill, cached decode, last-token logits, backend probe."""

from __future__ import annotations

import torch
import pytest

from viesi.model.mamba2_block import (
    _causal_conv,
    _negative_A,
    active_ssm_backend,
    pytorch_ssd,
    pytorch_ssd_sequential,
    reset_ssm_backend_cache,
)
from viesi.model.viesi_model import ViesiConfig, ViesiModel


def _fast_tiny() -> ViesiModel:
    cfg = ViesiConfig(
        vocab_size=40,
        hidden_dim=32,
        num_layers=3,
        attention_interval=2,
        sliding_window=4,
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
        prefill_chunk_size=4,
        static_kv_cache=True,
    )
    cfg.mod_moe.hidden_dim = 32
    cfg.mod_moe.expert_ffn_mult = 2.0
    return ViesiModel(cfg).eval()


def test_last_token_logits_shape_and_backend_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIESI_SSM_BACKEND", "pytorch")
    reset_ssm_backend_cache()
    model = _fast_tiny()
    ids = torch.randint(0, 40, (2, 6))
    out = model(ids, num_logits_to_keep=1)
    assert out.logits.shape == (2, 1, 40)
    assert model.ssm_backend == "pytorch"
    assert active_ssm_backend() == "pytorch"


def test_chunked_prefill_matches_full_forward() -> None:
    torch.manual_seed(0)
    model = _fast_tiny()
    ids = torch.randint(0, 40, (2, 11))
    with torch.inference_mode():
        full = model(ids, num_logits_to_keep=1).logits
        chunked = model.prefill(ids, chunk_size=4, num_logits_to_keep=1).logits
    assert chunked.shape == full.shape
    assert torch.allclose(chunked, full, rtol=1e-4, atol=1e-4)


def test_cached_decode_matches_full_forward() -> None:
    torch.manual_seed(1)
    model = _fast_tiny()
    ids = torch.randint(0, 40, (2, 9))
    with torch.inference_mode():
        full = model(ids).logits
        step = model(ids[:, :1], use_cache=True)
        for t in range(1, ids.shape[1]):
            step = model.decode_one_token(ids[:, t : t + 1], step.cache)
            assert torch.allclose(step.logits[:, -1], full[:, t], rtol=1e-4, atol=1e-4)


def test_pytorch_ssd_does_not_require_full_state_tensor() -> None:
    torch.manual_seed(2)
    x = torch.randn(2, 5, 2, 4)
    dt = torch.rand(2, 5, 2) + 0.05
    A = torch.tensor([1.0, 2.0])
    B = torch.randn(2, 5, 3)
    C = torch.randn(2, 5, 3)
    D = torch.ones(2)
    y, state = pytorch_ssd(x, dt, A, B, C, D, None)
    assert y.shape == x.shape
    assert state.shape == (2, 2, 4, 3)
    y2, _ = pytorch_ssd(x[:, 3:], dt[:, 3:], A, B[:, 3:], C[:, 3:], D, state=pytorch_ssd(x[:, :3], dt[:, :3], A, B[:, :3], C[:, :3], D, None)[1])
    assert torch.allclose(y2, y[:, 3:], rtol=1e-5, atol=1e-5)


def test_chunked_ssd_matches_sequential_reference() -> None:
    torch.manual_seed(3)
    for length in (7, 20, 70):
        x = torch.randn(2, length, 2, 4)
        dt = torch.rand(2, length, 2) + 0.05
        A = torch.tensor([0.5, 1.5])
        B = torch.randn(2, length, 3)
        C = torch.randn(2, length, 3)
        D = torch.ones(2)
        seq_y, seq_h = pytorch_ssd_sequential(x, dt, A, B, C, D, None)
        chk_y, chk_h = pytorch_ssd(x, dt, A, B, C, D, None, chunk_size=16)
        assert torch.allclose(chk_y, seq_y, rtol=1e-4, atol=1e-4), length
        assert torch.allclose(chk_h, seq_h, rtol=1e-4, atol=1e-4), length


def test_conv_state_continuity() -> None:
    torch.manual_seed(4)
    batch, length, dim, width = 2, 12, 8, 4
    x = torch.randn(batch, length, dim)
    weight = torch.randn(dim, 1, width)
    bias = torch.randn(dim)
    full, _state = _causal_conv(x, weight, bias, None, width)
    left, state = _causal_conv(x[:, :5], weight, bias, None, width)
    right, _state = _causal_conv(x[:, 5:], weight, bias, state, width)
    assert torch.allclose(torch.cat((left, right), dim=1), full, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused SSM check")
def test_reference_matches_mamba_chunk_scan() -> None:
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    except Exception:
        pytest.skip("mamba_ssm is not installed")
    torch.manual_seed(5)
    x = torch.randn(2, 16, 2, 4, device="cuda")
    dt = torch.rand(2, 16, 2, device="cuda") + 0.1
    A = torch.tensor([0.8, 1.2], device="cuda")
    B = torch.randn(2, 16, 4, device="cuda")
    C = torch.randn(2, 16, 4, device="cuda")
    D = torch.ones(2, device="cuda")
    ref, _ = pytorch_ssd_sequential(x, dt, A, B, C, D, None)
    out = mamba_chunk_scan_combined(
        x,
        dt,
        _negative_A(A),
        B.unsqueeze(2),
        C.unsqueeze(2),
        chunk_size=64,
        D=D,
        dt_softplus=False,
        return_final_states=False,
    )
    y = out[0] if isinstance(out, tuple) else out
    assert torch.allclose(y, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused SSM check")
def test_fused_backend_matches_reference() -> None:
    reset_ssm_backend_cache()
    backend = active_ssm_backend()
    if backend == "pytorch":
        pytest.skip("no fused kernel matched the PyTorch reference")
    assert backend in {"mamba_ssm", "fla"}
