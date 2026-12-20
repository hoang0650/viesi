"""Independent dense reference for the optional Global MLA copy logit term."""
import pytest
import torch
import torch.nn.functional as F

from benchmarks.bench_retrieval_controls import tensor_bytes
from scripts.llama3_to_viesi.common import make_config
from viesi import ViesiModel
from viesi.model import global_mla
from viesi.model.ngram_memory import NGramMemory


IDS = torch.tensor([list(b"abc77y7zq9?abc7"), list(b"abaaba89aba8aba")])
OPTIONS = dict(gain=1.75, window=8, continuation_gain=2.25)


def _model(heads=1, layers=2):
    cfg = make_config(257, 32, layers, 64, 4, 16, 2, (1,), True)
    cfg.global_retrieval_heads = heads
    cfg.global_retrieval_scale = 1.25
    cfg.long_context_rope = True
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        return ViesiModel(cfg).eval()


@pytest.fixture
def tiles(monkeypatch):
    monkeypatch.setattr(global_mla.GlobalLatentCache, "page_size", 3)
    monkeypatch.setattr(global_mla, "_KEY_TILE", 5)
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 4)
    monkeypatch.setattr(global_mla, "_FLASH_TILE", 5)
    project = global_mla._project
    offsets = []

    def bounded(layer, latent, offset):
        assert latent.size(1) <= 5
        offsets.append(offset)
        return project(layer, latent, offset)

    monkeypatch.setattr(global_mla, "_project", bounded)
    return offsets


def _bias(row, order, minimum):
    """Scan each prefix chronologically, with no sorted or interval lookup."""
    width = OPTIONS["window"]
    links, counts = [], {}
    bias = torch.zeros(len(row), len(row))
    for q in range(len(row)):
        if q + 1 >= order:
            key = tuple(row[q + 1 - order:q + 1])
            hits = counts.setdefault(key, [])
            if len(hits) == 1:
                links.append((q, hits[0] + 1))
            hits.append(q)
        for k in range(q + 1):
            support = sum(q - t < width and start <= k < start + width for t, start in links)
            if support >= minimum:
                bias[q, k] = OPTIONS["gain"]
                if q and k >= 2 and row[k-2:k] == row[q-1:q+1]:
                    bias[q, k] += OPTIONS["continuation_gain"]
    return bias


def _dense(layer, fused, order, minimum, heads):
    # The content heads have Q/K normalization and scaling but no RoPE.
    def shape(x):
        return x.unflatten(-1, (layer.num_heads, layer.head_dim)).transpose(1, 2)[:, :heads]

    raw, latent = fused.split((layer.hidden_size, layer.kv_latent_dim), -1)
    q = layer.q_norm(shape(raw)) * layer.global_retrieval_scale
    k = layer.k_norm(shape(layer.k_up(latent)))
    bias = torch.stack([_bias(row, order, minimum) for row in IDS.tolist()])[:, None]
    scores = q @ k.transpose(-1, -2) / layer.head_dim**.5 + bias
    future = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1)
    mass = scores.masked_fill(future, -torch.inf).softmax(-1)
    # Keep the denominator over all causal keys. One-hot multiplication sums
    # repeated token IDs independently of the sparse production implementation.
    supported = (mass * bias.gt(0)).mean(1)
    return supported @ F.one_hot(IDS, 257).float()


@pytest.mark.parametrize("heads,order,minimum", [(1, 1, 1), (2, 2, 2)])
@torch.inference_mode()
def test_full_logits_match_dense_copy_across_key_tiles(tiles, heads, order, minimum):
    net = _model(heads)
    opts = dict(OPTIONS, order=order, min_matches=minimum)
    net.configure_ngram_memory(**opts)
    layer = net.layers[1]["hybrid"].core
    fused = []
    hook = layer.q_kv.register_forward_hook(lambda m, args, out: fused.append(out))
    before = net(IDS).logits
    hook.remove()
    expected = _dense(layer, fused[0], order, minimum, heads)
    assert not expected[:, 0].any()
    assert 0 < expected[0, -2, ord("7")] < expected[0, -2].sum() < 1
    net.configure_ngram_memory(**opts, copy_gain=8.)
    delta = net(IDS).logits - before
    torch.testing.assert_close(delta, expected * 8., atol=3e-6, rtol=3e-6)
    assert not delta[expected == 0].any()
    assert {0, 5, 10}.issubset(tiles)


@pytest.mark.parametrize("layers", [2, 3])
@torch.inference_mode()
def test_copy_causality_chunked_suffix_and_paged_decode(tiles, layers):
    net = _model(2, layers)
    net.configure_ngram_memory(**OPTIONS, order=1, copy_gain=8.)
    full = net(IDS).logits
    changed = IDS.clone()
    changed[:, 6:] = ord("a")
    torch.testing.assert_close(net(changed).logits[:, :6], full[:, :6])
    torch.testing.assert_close(net.prefill(IDS, chunk_size=5, num_logits_to_keep=None).logits,
                               full, atol=3e-5, rtol=3e-5)

    # Zero, partial, then full chunk retained. The LM head only sees requested rows.
    rows = []
    hook = net.lm_head.register_forward_pre_hook(lambda m, args: rows.append(args[0].size(1)))
    part = net.prefill(IDS[:, :-1], chunk_size=5, num_logits_to_keep=6)
    hook.remove()
    assert rows == [2, 4]
    torch.testing.assert_close(part.logits, full[:, -7:-1], atol=3e-5, rtol=3e-5)
    tiles.clear()
    decoded = net.decode_one_token(IDS[:, -1:], part.cache)
    torch.testing.assert_close(decoded.logits, full[:, -1:], atol=3e-5, rtol=3e-5)
    assert {0, 3, 6, 9, 12}.issubset(tiles)
    assert torch.equal(decoded.cache.hybrid[1].ngram_history[1], IDS)


@torch.inference_mode()
def test_runtime_only_prior_uses_no_extra_persistent_storage(tiles):
    net = _model()
    config = net.config.to_dict()
    weights = {k: v.clone() for k, v in net.state_dict().items()}
    net.configure_ngram_memory(**OPTIONS, order=1)
    plain = net.prefill(IDS)
    net.configure_ngram_memory(**OPTIONS, order=1, copy_gain=8.)
    copied = net.prefill(IDS)
    assert not torch.equal(plain.logits, copied.logits)
    assert tensor_bytes(plain.cache) == tensor_bytes(copied.cache)
    a, b = plain.cache.hybrid[1], copied.cache.hybrid[1]
    assert set(vars(a)) == set(vars(b)) and len(b.ngram_history) == 3
    torch.testing.assert_close(a.pages, b.pages, rtol=0, atol=0)
    torch.testing.assert_close(a.ngram_history[1:], b.ngram_history[1:], rtol=0, atol=0)
    with pytest.raises(ValueError, match="fresh cache"):
        net.decode_one_token(IDS[:, :1], plain.cache)
    net.configure_ngram_memory(**OPTIONS, order=1, copy_gain=0.)
    with pytest.raises(ValueError, match="fresh cache"):
        net.decode_one_token(IDS[:, :1], copied.cache)
    torch.testing.assert_close(net.prefill(IDS).logits, plain.logits, atol=0, rtol=0)
    assert net.config.to_dict() == config
    torch.testing.assert_close(net.state_dict(), weights, rtol=0, atol=0)


def test_copy_gain_requires_enabled_reader_and_finite_nonnegative_gain():
    net = _model()
    assert NGramMemory().copy_gain == 0.
    with pytest.raises(ValueError, match="enabled"):
        net.configure_ngram_memory(copy_gain=8.)
    for invalid in (-1., float("inf"), -float("inf"), float("nan")):
        with pytest.raises(ValueError, match="copy"):
            NGramMemory(copy_gain=invalid)
        with pytest.raises(ValueError, match="copy"):
            net.configure_ngram_memory(gain=2., copy_gain=invalid)


@torch.inference_mode()
def test_nonterminal_reader_collects_only_tiles_overlapping_requested_logits(tiles, monkeypatch):
    from viesi.model.ngram_memory import NGramContext
    net = _model(layers=3)
    net.configure_ngram_memory(**OPTIONS, order=1, copy_gain=8.)
    expected = net(IDS).logits[:, -1:]
    starts = []
    original = NGramContext.record_copy

    def observe(self, copies, q_start, lse):
        starts.append(q_start)
        return original(self, copies, q_start, lse)

    monkeypatch.setattr(NGramContext, "record_copy", observe)
    result = net.prefill(IDS, chunk_size=8, num_logits_to_keep=1)
    assert starts == [12]
    torch.testing.assert_close(result.logits, expected, atol=3e-5, rtol=3e-5)
