"""Global-only spectral scores, strict causality, and latent-cache parity."""
import sys

import pytest
import torch

from viesi.model import global_mla
from viesi.model.spectral_rope import ZetaSpectralRoPE
from viesi.model.viesi_model import ViesiConfig, ViesiModel
from viesi.reasoning import spectral_frequencies


def _network(kind="zeta", **kwargs):
    torch.manual_seed(130)
    return ViesiModel(ViesiConfig(
        hidden_dim=32, num_layers=2, num_heads=4, attention_interval=1, sliding_window=7,
        vocab_size=64, latent_dim=12, use_mod=False, use_moe=False, use_bitlinear=False,
        use_recurrent_depth=False, static_kv_cache=True, global_mla_layer_indices=(1,),
        global_retrieval_heads=2, attention_qk_norm=True, spectral_rope=kind, **kwargs,
    )).eval()


def test_zeta_constants_with_and_without_mpmath(monkeypatch):
    get = spectral_frequencies.zeta_ordinates
    actual = get(5)
    assert actual.dtype == torch.float64 and actual.device.type == "cpu"
    assert actual[:2].tolist() == [14.13472514, 21.02203964]
    assert actual.diff().min() > 0
    with pytest.raises(ValueError):
        get(1025)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "mpmath", None)
        spectral_frequencies._ordinate.cache_clear()
        assert torch.equal(actual, get(5))
    spectral_frequencies._ordinate.cache_clear()
    mp = pytest.importorskip("mpmath")
    exact = torch.tensor([float(mp.zetazero(i).imag) for i in range(1, 6)], dtype=torch.float64)
    torch.testing.assert_close(actual, exact, atol=5.01e-9, rtol=0)


def test_only_global_has_positional_weights_and_controls_match():
    baseline = _network(None)
    assert all("spectral" not in key for key in baseline.state_dict())
    assert "spectral_rope" not in baseline.config.to_dict()["model"]
    variants = [_network(k) for k in ("zeta", "standard", "random")]
    for model in variants:
        local, layer = [row["hybrid"].core for row in model.layers]
        assert local.spectral_rope is None and layer.rotary is None
        assert layer.spectral_rope.alpha.sigmoid().max() < .02
        with pytest.raises(ValueError, match="Global MLA"):
            local.enable_spectral_rope()
        with pytest.raises(ValueError, match="long_context_rope"):
            model.configure_long_context(long_context_rope=True)
        torch.testing.assert_close(variants[0].state_dict(), model.state_dict(), atol=0, rtol=0)
    freqs = [net.layers[1]["hybrid"].core.spectral_rope.frequencies for net in variants]
    assert len(set(freqs)) == 3
    assert freqs[1] == pytest.approx((1., .1, .01, .001))
    scaled = _network(spectral_rope_scale=256).layers[1]["hybrid"].core.spectral_rope
    assert tuple(f * 256 for f in scaled.frequencies) == freqs[0]


def test_dense_reference_and_retrieval_gradients(monkeypatch):
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 5)
    monkeypatch.setattr(global_mla, "_KEY_TILE", 7)
    core = _network().layers[1]["hybrid"].core
    branch = core.spectral_rope
    x = torch.randn(1, 19, 32)
    pairs = torch.tensor([[[6, 1], [18, 4]]])
    out, loss = core(x, retrieval=pairs)

    h = core.norm(x)
    raw, latent = core._q_and_latent(h)
    q, k = core._query(raw, 1, 19), core._keys(latent, 1, 19)
    v = core._shape(core.v_up(latent), 1, 19)
    # An independent complex-valued rotation oracle for Q and K.
    phase = torch.outer(torch.arange(19).float(), torch.tensor(branch.frequencies))
    rotor = torch.polar(torch.ones_like(phase), phase)
    qp = torch.view_as_complex(branch.q_pe(h).reshape(1, 19, 4, 4, 2)).transpose(1, 2) * rotor
    kp = torch.view_as_complex(branch.k_pe(latent).reshape(1, 1, 19, 4, 2)) * rotor
    pos = (qp @ kp.mH).real * branch.alpha.sigmoid()[None, :, None, None]
    scores = (q @ k.transpose(-1, -2) + pos) * core.head_dim ** -.5
    scores.masked_fill_(torch.ones(19, 19, dtype=torch.bool).triu(1), -torch.inf)
    ref = x + core.o_proj((scores.softmax(-1) @ v).transpose(1, 2).reshape_as(x))
    ref_loss = -scores.log_softmax(-1)[0, :2, [5, 17], [1, 4]].sum() / 2
    torch.testing.assert_close(out, ref, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(loss, ref_loss)
    loss.backward()
    for param in (branch.q_pe.weight, branch.k_pe.weight, branch.alpha, core.q_kv.weight):
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0


@pytest.mark.parametrize("with_reader", [False, True])
@torch.inference_mode()
def test_causal_paged_prefill_suffix_and_decode(monkeypatch, with_reader):
    monkeypatch.setattr(global_mla.GlobalLatentCache, "page_size", 7)
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 9)
    monkeypatch.setattr(global_mla, "_KEY_TILE", 11)
    model = _network()
    layer = model.layers[1]["hybrid"].core
    layer.spectral_rope.alpha.fill_(2.)
    if with_reader:
        model.configure_ngram_memory(gain=2., order=1, window=5, copy_gain=2.)
    ids = torch.randint(0, 64, (2, 48))
    full = model(ids).logits
    changed = ids.clone()
    changed[:, 28:] = 0
    torch.testing.assert_close(model(changed).logits[:, :28], full[:, :28])
    first = model.prefill(ids[:, :31], chunk_size=10, num_logits_to_keep=12)
    torch.testing.assert_close(first.logits, full[:, 19:31], atol=3e-5, rtol=3e-5)
    second = model.prefill(ids[:, 31:-1], cache=first.cache, chunk_size=6)
    torch.testing.assert_close(second.logits, full[:, -2:-1], atol=3e-5, rtol=3e-5)
    final = model.decode_one_token(ids[:, -1:], second.cache)
    torch.testing.assert_close(final.logits, full[:, -1:], atol=3e-5, rtol=3e-5)
    assert all(page.size(-1) == 12 for page in final.cache.hybrid[1].pages)


def test_gate_closed_preserves_content_scale_and_raw_latent():
    core = _network(None).layers[1]["hybrid"].core
    x = torch.randn(2, 13, 32)
    expected, pages = core(x, use_cache=True)
    core.enable_spectral_rope()
    with torch.no_grad():
        core.spectral_rope.alpha.fill_(-100)
    actual, cached = core(x, use_cache=True)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(cached.pages, pages.pages, atol=0, rtol=0)


def test_meta_load_and_fp32_tables_after_inference_and_conversion():
    src = _network()
    with torch.device("meta"):
        model = _network()
    model.load_state_dict(src.state_dict(), strict=True, assign=True)
    branch = model.layers[1]["hybrid"].core.spectral_rope
    with torch.inference_mode():
        q = torch.randn(2, 2, 32)
        before = branch.query(q, 4094)
        old = branch.cos
        torch.testing.assert_close(before, branch.query(q, 4094))
        assert old is branch.cos and old.size(0) == 4096
        branch.query(q, 4095)
        torch.testing.assert_close(before, branch.query(q, 4094))
        assert branch.cos.size(0) >= 4097
        assert set(branch.state_dict()) == {"q_pe.weight", "k_pe.weight", "alpha"}
        branch.alpha.fill_(-3.12345)
        saved = branch.alpha.clone()
    model(torch.arange(10)[None]).logits.sum().backward()
    model.bfloat16()
    assert branch.alpha.dtype == branch.alpha.grad.dtype == torch.float32
    assert torch.equal(saved, branch.alpha)
    assert branch.q_pe.weight.dtype == torch.bfloat16
    assert torch.isfinite(model(torch.arange(10)[None]).logits).all()
    assert branch.cos.dtype == branch.sin.dtype == torch.float32


@pytest.mark.parametrize("bad", [{"dim": 3}, {"dim": 0}, {"scale": float("nan")}, {"scale": 0}])
def test_invalid_frequency_setup_fails_closed(bad):
    with pytest.raises(ValueError):
        ZetaSpectralRoPE(32, 12, 4, **bad)
