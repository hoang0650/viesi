"""Exact, causal n-gram links and the production CPU prefill/decode entry points."""
import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from benchmarks import bench_mla_binding as bench
from benchmarks.bench_mla_retrieval import build
from scripts.llama3_to_viesi.common import make_config
from viesi import ViesiModel
from viesi.model import global_mla
from viesi.model.ngram_memory import NGramMemory


def _reference(row, order, window, min_matches=1):
    """Chronological oracle, independent of the sorted implementation."""
    history, links = {}, []
    mask = torch.zeros(len(row), len(row))
    for t in range(len(row)):
        if t + 1 < order:
            links.append(-1)
        else:
            key = tuple(row[t - order + 1:t + 1])
            earlier = history.setdefault(key, [])
            links.append(earlier[0] + 1 if len(earlier) == 1 else -1)
            earlier.append(t)
        for src in links[-window:]:
            if src >= 0:
                mask[t, src:src + window] += 1.
    return links, (mask >= min_matches).float()


@pytest.mark.parametrize("order,window", [(1, 1), (2, 7), (4, 11), (40, 3)])
def test_exact_link_and_tiled_bias_oracle(order, window):
    ids = torch.tensor([[0, 9999999999, 3, 2, 1, 0, 9999999999, 3, 2, 1, 0, 9999999999, 3, 2, 1],
                        [0, 0, 0, 0, 0, 0, 3, 1, 2, 3, 2, 1, 2, 3, 2]])
    options = NGramMemory(2.5, order, window)
    links, masks = zip(*(_reference(row, order, window) for row in ids.tolist()))
    torch.testing.assert_close(options.links(ids), torch.tensor(links))
    ctx = options.prepare(ids, None, ids.size(1))
    for a, b, c, d in [(0, 15, 0, 15), (7, 12, 2, 9), (0, 5, 6, 13), (14, 15, 0, 1)]:
        torch.testing.assert_close(ctx.bias(a, b-a, c, d-c)[:, 0], torch.stack(masks)[:, a:b, c:d] * 2.5)
    for length in range(1, ids.size(1)):
        assert torch.equal(options.links(ids[:, :length]), options.links(ids)[:, :length])


def test_distinct_grams_filter_incidental_repeats_without_stacking_gain():
    ids = torch.tensor([list(b"abcd+++hello!!---abcd...hello")])
    options = NGramMemory(gain=3., order=4, window=10, min_matches=2)
    ctx = options.prepare(ids, None, 1)
    bias = ctx.bias(0, ids.size(1), 0, ids.size(1))[0, 0]
    _, mask = _reference(ids[0].tolist(), 4, 10, 2)
    torch.testing.assert_close(bias, mask * 3.)
    assert bias[-1, 4] == 0 and bias[-1, 12] == 3
    assert bias.max() == 3
    for threshold in [0, True, 11]:
        with pytest.raises(ValueError, match="min_matches"):
            NGramMemory(window=10, min_matches=threshold)


def test_continuation_bias_is_confined_to_supported_keys_across_tiles():
    rows = [list(b"alpha abcd! ... alpha ab"), list(b"bravo xyzy! ... bravo xy")]
    ids = torch.tensor(rows)
    opts = NGramMemory(gain=5., order=4, window=12, min_matches=2, continuation_gain=6.)
    expected = torch.zeros((2, ids.size(1), ids.size(1)))
    for b, row in enumerate(rows):
        _, supported = _reference(row, 4, 12, 2)
        for q in range(len(row)):
            for k in range(len(row)):
                follows = q >= 1 and k >= 2 and row[q-1:q+1] == row[k-2:k]
                expected[b, q, k] = supported[q, k] * (5 + 6 * follows)
    assert expected[0, -1, 8] == 11 and expected[0, -1, 9] == 5
    ctx = opts.prepare(ids, None, ids.size(1))
    for a, b in [(0, 1), (0, 13), (13, 24), (23, 24)]:
        for c, d in [(0, 1), (1, 8), (8, 24)]:
            actual = ctx.bias(a, b-a, c, d-c)[:, 0]
            torch.testing.assert_close(actual, expected[:, a:b, c:d])
    for gain in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="continuation"):
            NGramMemory(continuation_gain=gain)


@pytest.mark.parametrize("order,window", [(1, 1), (2, 5), (4, 36), (21, 3)])
def test_decode_reuses_link_tail_and_matches_full_history(monkeypatch, order, window):
    ids = torch.tensor([list(b"abcdefgxyabcdzabcdefgxyabcd"), list(b"aaaabbbbcccaaaabbbbccdddaaa")])
    options = NGramMemory(4., order, window)
    reference = options.prepare(ids, None, ids.size(1))
    current = options.prepare(ids[:, :1], None, 1)
    monkeypatch.setattr(NGramMemory, "links", lambda *a: pytest.fail("decode re-sorted the history"))
    for pos in range(1, ids.size(1)):
        history = current.history()
        assert history[-1].shape == (ids.size(0), window - 1)
        cache = SimpleNamespace(length=pos, ngram_history=history)
        current = options.prepare(ids[:, pos:pos + 1], cache, 1)
        assert torch.equal(current.bias(pos, 1, 0, pos + 1), reference.bias(pos, 1, 0, pos + 1))


@torch.inference_mode()
def test_dense_causal_scores_change_only_content_heads(monkeypatch):
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 5)
    monkeypatch.setattr(global_mla, "_KEY_TILE", 7)
    net = build("aligned", 9).eval()
    net.configure_long_context(long_context_rope=True)
    layer = net.layers[-1]["hybrid"].core
    ids = torch.tensor([list(b"abcdefgh..cdef..one.cdef..true")])
    q = torch.randn(1, 2, ids.size(1), layer.head_dim)
    latent = torch.randn(1, ids.size(1), layer.kv_latent_dim)
    opts = NGramMemory(3., 3, 7)
    context = opts.prepare(ids, None, ids.size(1))
    out, _ = global_mla.global_attention(layer, q, latent, None, False, ngram=context)
    k, v = global_mla._project(layer, latent, 0)
    mask = torch.zeros(1, 2, ids.size(1), ids.size(1))
    mask[0, 0] = _reference(ids[0].tolist(), 3, 7)[1] * 3.
    mask.masked_fill_(torch.ones_like(mask, dtype=torch.bool).triu(1), -torch.inf)
    ref = F.scaled_dot_product_attention(layer.rotate(q, 0), k, v, attn_mask=mask)
    plain = global_mla.global_attention(layer, q, latent, None, False)[0]
    torch.testing.assert_close(out, ref, rtol=3e-6, atol=3e-6)
    torch.testing.assert_close(out[:, 1], plain[:, 1], rtol=3e-6, atol=3e-6)
    assert not torch.allclose(out[:, 0], plain[:, 0])


@pytest.mark.parametrize("continuation", [0., 6.])
@pytest.mark.parametrize("terminal", [False, True])
@torch.inference_mode()
def test_paged_chunking_suffix_decode_and_future_independence(monkeypatch, terminal, continuation):
    monkeypatch.setattr(global_mla.GlobalLatentCache, "page_size", 7)
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 9)
    monkeypatch.setattr(global_mla, "_KEY_TILE", 11)
    torch.manual_seed(11)
    cfg = make_config(257, 32, 2 if terminal else 4, 64, 4, 16, 2, (1,), True)
    cfg.global_retrieval_heads = 2
    cfg.long_context_rope = True
    cfg.sliding_window = 8
    net = ViesiModel(cfg).eval()
    net.configure_ngram_memory(gain=4., order=4, window=17, continuation_gain=continuation)
    ids = torch.tensor([list(b"one abcde 9876. two fghij 4321. read abcde. then abcde or fghij.")])
    full = net(ids).logits
    alt = ids.clone()
    alt[:, 42:] = ord("z")
    torch.testing.assert_close(net(alt).logits[:, :42], full[:, :42])
    first = net.prefill(ids[:, :40], chunk_size=8, num_logits_to_keep=13)
    torch.testing.assert_close(first.logits, full[:, 27:40], rtol=3e-5, atol=3e-5)
    second = net.prefill(ids[:, 40:-1], chunk_size=6, cache=first.cache, num_logits_to_keep=1)
    torch.testing.assert_close(second.logits, full[:, -2:-1], rtol=3e-5, atol=3e-5)
    saved = second.cache.hybrid[1].fork()
    decoded = net.decode_one_token(ids[:, -1:], second.cache)
    torch.testing.assert_close(decoded.logits, full[:, -1:], rtol=3e-5, atol=3e-5)
    assert torch.equal(saved.ngram_history[1], ids[:, :-1])
    assert torch.equal(decoded.cache.hybrid[1].ngram_history[1], ids)
    assert saved.length == ids.size(1) - 1
    assert decoded.cache.hybrid[1].ngram_history[1].nbytes == ids.nbytes


def test_runtime_opt_in_keeps_state_keys_and_prevents_cache_mixing():
    model = build("aligned", 13).eval()
    default = build("baseline", 13)
    ids = torch.arange(16)[None]
    before = model(ids).logits.detach()
    config = model.config.to_dict()
    with pytest.raises(ValueError, match="retrieval heads"):
        default.configure_ngram_memory(gain=2.)
    with pytest.raises(ValueError, match="enabled"):
        model.configure_ngram_memory(continuation_gain=1.)
    for options in (dict(gain=-1), dict(gain=float("inf")), dict(gain=1, order=0), dict(gain=1, window=1.5)):
        with pytest.raises(ValueError):
            model.configure_ngram_memory(**options)
    with torch.inference_mode():
        legacy = model.prefill(ids).cache
    model.configure_ngram_memory(gain=5.)
    with pytest.raises(ValueError, match="CPU evaluation"):
        model(ids)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="fresh cache"):
            model.decode_one_token(ids[:, :1], legacy)
        active = model.prefill(ids).cache
        assert legacy.hybrid[-1].length == 16
        model.configure_ngram_memory(gain=5., continuation_gain=1.)
        with pytest.raises(ValueError, match="fresh cache"):
            model.decode_one_token(ids[:, :1], active)
        model.configure_ngram_memory(gain=3.)
        with pytest.raises(ValueError, match="fresh cache"):
            model.decode_one_token(ids[:, :1], active)
        model.configure_ngram_memory()
        with pytest.raises(ValueError, match="fresh cache"):
            model.decode_one_token(ids[:, :1], active)
    assert model.config.to_dict() == config
    default.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(model(ids).logits.detach(), before, atol=0, rtol=0)


def test_binding_metric_requires_query_and_value_changes(monkeypatch):
    # A query-insensitive copier of the first named record cannot pass either pair.
    def copy_one(_model, ids):
        import re
        return list(re.search(rb"\d{7}", bytes(ids)).group())
    monkeypatch.setattr(bench.base, "greedy", copy_one)
    scores = bench.binding_scores(None, set())
    assert scores["single"] == 12 and scores["individual"] == 24
    assert scores["all_four"] == scores["original_pairs"] == scores["swapped_pairs"] == 0
    assert scores["query_changed"] == 0
    left = bench.examples(random.Random(2), True)
    right = bench.examples(random.Random(2), True)
    torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert left[0].shape == (8, 128) and left[-1].shape == (8, 7, 2)


def test_confirmation_reuses_one_model_and_exercises_all_three_read_modes(monkeypatch):
    model = build("aligned", 2).eval()
    observed = []
    def constant(net, ids):
        assert net is model and len(ids) == 4096
        memory = net._ngram_memory
        observed.append(memory.min_matches if memory else 0)
        return list(b"0000000")

    monkeypatch.setattr(bench.base, "greedy", constant)
    monkeypatch.setattr(bench.base, "evaluate", lambda *args: {})
    result = bench.confirm(model, set())
    assert observed[:180] == [0] * 60 + [1] * 60 + [2] * 60
    assert all(v == 2 for v in observed[180:])
    assert all(not s["all_four"] for s in result["confirmation_by_min_matches"].values())
