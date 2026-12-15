"""0.3.6: RMSNorm eps is never None, fused path fails once, RoPE and GUE wiring."""

from __future__ import annotations

import warnings

import pytest
import torch

from viesi.model.mamba2_block import (
    Mamba2Block,
    _fused_rms_norm_cuda,
    fused_rms_norm,
    reset_ssm_backend_cache,
    rms_norm_eps,
)
from viesi.model.viesi_model import ViesiConfig, ViesiModel
from viesi.reasoning.riemann_priors import zeta_rope_tables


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


def test_rms_eps_is_never_none() -> None:
    bare = torch.nn.RMSNorm(4)
    assert bare.eps is None
    x = torch.randn(2, 4)
    eps = rms_norm_eps(bare, x)
    assert eps is not None and eps > 0
    block = Mamba2Block(16, d_state=4, headdim=8, use_bitlinear=False, quantize_activations=False)
    assert block.norm.eps == 1e-6
    assert rms_norm_eps(block.norm, torch.randn(2, 16)) == 1e-6
    assert fused_rms_norm(torch.randn(2, 16), block.norm).shape == (2, 16)


def test_fused_norm_disables_after_one_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import viesi.model.mamba2_block as block_mod

    reset_ssm_backend_cache()
    monkeypatch.delenv("VIESI_SSM_STRICT", raising=False)
    fake = types.ModuleType("mamba_ssm.ops.triton.layer_norm")

    def boom(*_args, **_kwargs):
        raise RuntimeError("eps was None")

    fake.rms_norm_fn = boom
    for name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops.triton.layer_norm", fake)
    norm = torch.nn.RMSNorm(4, eps=1e-6)
    x = torch.randn(2, 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = _fused_rms_norm_cuda(x, norm)
        second = _fused_rms_norm_cuda(x, norm)
    assert first.shape == x.shape and second.shape == x.shape
    assert block_mod._FUSED_NORM_OK is False
    assert len(caught) == 1
    monkeypatch.setenv("VIESI_SSM_STRICT", "1")
    block_mod._FUSED_NORM_OK = True
    with pytest.raises(RuntimeError):
        _fused_rms_norm_cuda(x, norm)


def test_zeta_rope_changes_full_forward_and_decode() -> None:
    torch.manual_seed(0)
    plain = _tiny().eval()
    roped = _tiny().eval()
    roped.load_state_dict(plain.state_dict())
    for module in roped.modules():
        if getattr(module, "zeta_rope", None) is False and hasattr(module, "head_dim"):
            cos, sin = zeta_rope_tables(module.head_dim, max_pos=32)
            module.rope_cos = cos
            module.rope_sin = sin
            module.zeta_rope = True
    ids = torch.randint(0, 40, (1, 6))
    with torch.inference_mode():
        full_plain = plain(ids).logits
        full_rope = roped(ids).logits
        pre_plain = plain.prefill(ids[:, :4], num_logits_to_keep=1)
        pre_rope = roped.prefill(ids[:, :4], num_logits_to_keep=1)
        step_plain = plain.decode_one_token(ids[:, 4:5], pre_plain.cache).logits
        step_rope = roped.decode_one_token(ids[:, 4:5], pre_rope.cache).logits
    assert not torch.allclose(full_plain, full_rope)
    assert not torch.allclose(step_plain, step_rope)


def test_gue_flag_trains_latent_rows_without_verifiable_depth() -> None:
    torch.manual_seed(0)
    plain = _tiny()
    gue = _tiny()
    gue.load_state_dict(plain.state_dict())
    plain.config.recurrent_depth.enable_gue_loss = False
    gue.config.recurrent_depth.enable_gue_loss = True
    gue.config.recurrent_depth.enable_verifiable_depth = False
    plain.train()
    gue.train()
    ids = torch.randint(0, 40, (2, 4))
    loss_plain = plain(ids, labels=ids).loss
    loss_gue = gue(ids, labels=ids).loss
    assert torch.isfinite(loss_gue)
    assert not torch.allclose(loss_plain, loss_gue)
    loss_gue.backward()
    grads = [
        module.q_kv.weight.grad[-module.kv_latent_dim :]
        for module in gue.modules()
        if hasattr(module, "q_kv") and module.q_kv.weight.grad is not None
    ]
    assert grads and any(torch.count_nonzero(grad) > 0 for grad in grads)


def test_cpu_decode_compile_does_not_grow_every_step() -> None:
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_rms_path_is_taken() -> None:
    try:
        from mamba_ssm.ops.triton.layer_norm import rms_norm_fn  # noqa: F401
    except Exception:
        pytest.skip("mamba_ssm RMSNorm is not installed")
    from viesi.model.mamba2_block import FUSED_NORM_HITS

    reset_ssm_backend_cache()
    model = _tiny().cuda().eval()
    ids = torch.randint(0, 40, (1, 4), device="cuda")
    with torch.inference_mode():
        model.prefill(ids, num_logits_to_keep=1)
    assert FUSED_NORM_HITS > 0
