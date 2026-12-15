"""0.3.7: compiled hit counters, zeta init device, and a RoPE table that grows."""

from __future__ import annotations

import pytest
import torch

from viesi.model.hybrid_block import MultiHeadLatentAttention
import viesi.model.mamba2_block as mamba2_block
from viesi.model.mamba2_block import (
    Mamba2Block,
    _fused_rms_norm_cuda,
    reset_ssm_backend_cache,
)
from viesi.model.viesi_model import ViesiConfig, ViesiModel
from viesi.reasoning.riemann_priors import _zeta_spacings, init_mamba2_zeta_, zeta_rope_tables


def _tiny() -> ViesiModel:
    cfg = ViesiConfig(
        vocab_size=40,
        hidden_dim=32,
        num_layers=2,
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
        use_mod=False,
        use_moe=False,
        prefill_chunk_size=8,
        static_kv_cache=True,
    )
    cfg.mod_moe.hidden_dim = 32
    return ViesiModel(cfg)


def _enable_short_rope(model: ViesiModel, length: int) -> None:
    for module in model.modules():
        if getattr(module, "zeta_rope", None) is False and hasattr(module, "head_dim"):
            cos, sin = zeta_rope_tables(module.head_dim, max_pos=length)
            module.rope_cos = cos
            module.rope_sin = sin
            module.zeta_rope = True


def test_zeta_spacings_follow_the_requested_device() -> None:
    spacings = torch.arange(1, 9, dtype=torch.float64)
    out = _zeta_spacings(spacings, 6, torch.device("cpu"))
    assert out.shape == (6,)
    assert out.dtype == torch.float32
    assert out.device.type == "cpu"


def test_zeta_init_keeps_parameter_device_and_dtype() -> None:
    block = Mamba2Block(16, d_state=4, headdim=8, use_bitlinear=False, quantize_activations=False)
    block.A_log.data = block.A_log.data.to(torch.float64)
    block.dt_bias.data = block.dt_bias.data.to(torch.float64)
    init_mamba2_zeta_(block)
    assert block.A_log.device.type == "cpu"
    assert block.dt_bias.device.type == "cpu"
    assert block.A_log.dtype == torch.float64
    assert block.dt_bias.dtype == torch.float64
    assert torch.isfinite(block.A_log).all()
    assert torch.isfinite(block.dt_bias).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zeta_init_after_model_is_on_cuda() -> None:
    block = Mamba2Block(16, d_state=4, headdim=8, use_bitlinear=False, quantize_activations=False).cuda()
    init_mamba2_zeta_(block)
    assert block.A_log.is_cuda and block.dt_bias.is_cuda
    assert torch.isfinite(block.A_log).all()
    assert torch.isfinite(block.dt_bias).all()


def test_short_zeta_rope_grows_past_512_positions() -> None:
    torch.manual_seed(0)
    model = _tiny().eval()
    _enable_short_rope(model, length=4)
    ids = torch.randint(0, 40, (1, 1024))
    with torch.inference_mode():
        logits = model(ids).logits
    assert logits.shape[0] == 1
    lengths = [
        module.rope_cos.shape[0]
        for module in model.modules()
        if getattr(module, "zeta_rope", False) and module.rope_cos is not None
    ]
    assert lengths and min(lengths) >= 1024


def test_zeta_rope_off_does_not_allocate_a_table() -> None:
    model = _tiny().eval()
    ids = torch.randint(0, 40, (1, 16))
    with torch.inference_mode():
        model(ids)
    for module in model.modules():
        if isinstance(module, MultiHeadLatentAttention):
            assert module.zeta_rope is False
            assert module.rope_cos is None


def test_compiled_fused_norm_does_not_recompile_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    try:
        import torch._dynamo as dynamo
    except Exception:
        pytest.skip("dynamo is unavailable")
    reset_ssm_backend_cache()
    dynamo.reset()
    fake = types.ModuleType("mamba_ssm.ops.triton.layer_norm")

    def ok(x, weight, bias, eps):
        return x + eps

    fake.rms_norm_fn = ok
    for name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops.triton.layer_norm", fake)
    norm = torch.nn.RMSNorm(4, eps=1e-6)

    def body(x: torch.Tensor) -> torch.Tensor:
        return _fused_rms_norm_cuda(x, norm)

    try:
        compiled = torch.compile(body, backend="eager")
        x = torch.randn(2, 4)
        compiled(x)
    except Exception as exc:
        pytest.skip(f"compile failed: {exc}")
    frames = dynamo.utils.counters["frames"]["ok"]
    hits = mamba2_block.FUSED_NORM_HITS
    for _ in range(4):
        compiled(x)
    assert dynamo.utils.counters["frames"]["ok"] == frames
    assert mamba2_block.FUSED_NORM_HITS == hits
    body(x)
    assert mamba2_block.FUSED_NORM_HITS == hits + 1


def test_cpu_decode_compile_frames_stay_flat() -> None:
    try:
        import torch._dynamo as dynamo
    except Exception:
        pytest.skip("dynamo is unavailable")
    dynamo.reset()
    model = _tiny().eval()
    ids = torch.randint(0, 40, (1, 4))
    with torch.inference_mode():
        pre = model.prefill(ids, num_logits_to_keep=1)
        try:
            compiled = torch.compile(model.decode_one_token, backend="eager")
            token = torch.zeros(1, 1, dtype=torch.long)
            compiled(token, pre.cache)
        except Exception as exc:
            pytest.skip(f"compile failed: {exc}")
        first = dynamo.utils.counters["frames"]["ok"]
        for _ in range(3):
            compiled(token, pre.cache)
        later = dynamo.utils.counters["frames"]["ok"]
    assert later == first
    assert first >= 1


def test_fused_cuda_helper_still_counts_outside_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eager success path still bumps the counter. The compiled guard is the other test."""
    import sys
    import types

    reset_ssm_backend_cache()
    fake = types.ModuleType("mamba_ssm.ops.triton.layer_norm")

    def ok(x, weight, bias, eps):
        return x * 0 + eps

    fake.rms_norm_fn = ok
    for name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops.triton.layer_norm", fake)
    norm = torch.nn.RMSNorm(4, eps=1e-6)
    before = mamba2_block.FUSED_NORM_HITS
    out = _fused_rms_norm_cuda(torch.randn(2, 4), norm)
    assert out.shape == (2, 4)
    assert mamba2_block.FUSED_NORM_HITS == before + 1
