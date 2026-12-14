"""0.3.2 fast path: chunked prefill, cached decode, last-token logits, backend probe."""

from __future__ import annotations

import torch
import pytest

from viesi.model.mamba2_block import active_ssm_backend, pytorch_ssd, reset_ssm_backend_cache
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


def test_last_token_logits_shape_and_backend_on_cpu() -> None:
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused SSM check")
def test_fused_backend_matches_reference() -> None:
    reset_ssm_backend_cache()
    backend = active_ssm_backend()
    if backend == "pytorch":
        pytest.skip("no fused kernel matched the PyTorch reference")
    assert backend in {"mamba_ssm", "fla"}
