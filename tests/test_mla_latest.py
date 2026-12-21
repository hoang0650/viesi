"""Latest exact suffix continuation in the CPU Global MLA reader."""
from types import SimpleNamespace

import pytest
import torch

from scripts.llama3_to_viesi.common import make_config
from viesi import ViesiModel
from viesi.model import global_mla
from viesi.model.ngram_memory import NGramMemory


OPTIONS = dict(gain=16., order=2, window=10, copy_gain=12., latest=True)


def _oracle(row, order, window):
    # Independent chronological search. Compare complete slices, including
    # overlapping repeats, and never inspect a continuation past query q.
    expected = torch.zeros(len(row), len(row))
    for q in range(order, len(row)):
        for size in range(min(window, q), order - 1, -1):
            hits = [k for k in range(size, q + 1) if row[k-size:k] == row[q+1-size:q+1]]
            if hits:
                expected[q, hits[-1]] = OPTIONS["gain"]
                break
    return expected


@pytest.mark.parametrize("order,window", [(1, 1), (2, 2), (2, 10), (4, 8), (9, 20), (40, 41)])
def test_exact_longest_suffix_matches_oracle_and_decode(order, window, monkeypatch):
    gen = torch.Generator().manual_seed(73)
    ids = torch.randint(0, 3, (4, 36), generator=gen)
    ids[0].fill_(1)
    ids[1, 2::4] = 2**49
    ids[2, ::4] = -1
    opts = NGramMemory(gain=16., order=order, window=window, latest=True)
    expected = torch.stack([_oracle(row, order, window) for row in ids.tolist()])
    context = opts.prepare(ids, None, ids.size(1))
    torch.testing.assert_close(context.bias(0, 36, 0, 36)[:, 0], expected)
    torch.testing.assert_close(context.bias(5, 18, 3, 17)[:, 0], expected[:, 5:23, 3:20])
    # Raw links still identify the most recent order-gram even if a longer
    # suffix wins and points to a different continuation.
    short = torch.stack([_oracle(row, order, order) for row in ids.tolist()])
    links = torch.where(short.any(-1), short.argmax(-1), -1)
    assert torch.equal(opts.links(ids), links)
    chunk = opts.prepare(ids[:, :1], None, 1)
    monkeypatch.setattr(NGramMemory, "links", lambda *_: pytest.fail("decode re-sorted the prefix"))
    for q in range(1, ids.size(1)):
        cache = SimpleNamespace(length=q, ngram_history=chunk.history())
        chunk = opts.prepare(ids[:, q:q+1], cache, 1)
        torch.testing.assert_close(chunk.bias(q, 1, 0, q + 1)[:, 0, 0], expected[:, q, :q + 1])


def test_complete_suffix_beats_newer_partial_matches_and_ties_choose_latest():
    for prompt, value in [
        (b"abcde7|abX|cdZ|deY|abcde", ord("7")),
        (b"abcde7|abcde6|abcde8?abcde", ord("8")),
        (b"K=22# K=33# ?L=", None),
    ]:
        ids = torch.tensor([list(prompt)])
        opts = NGramMemory(**OPTIONS)
        ctx = opts.prepare(ids, None, 1)
        support = ctx.bias(len(prompt)-1, 1, 0, len(prompt))[0, 0, 0].nonzero().flatten()
        assert ids[0, support].tolist() == ([] if value is None else [value])
        prefix = opts.prepare(ids[:, :-1], None, 1)
        cache = SimpleNamespace(length=len(prompt)-1, ngram_history=prefix.history())
        step = opts.prepare(ids[:, -1:], cache, 1)
        assert torch.equal(step.best, ctx.best[:, -1:])


@pytest.fixture
def network(monkeypatch):
    monkeypatch.setattr(global_mla.GlobalLatentCache, "page_size", 3)
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 5)
    monkeypatch.setattr(global_mla, "_KEY_TILE", 4)
    cfg = make_config(257, 32, 2, 64, 4, 16, 2, (1,), True)
    cfg.global_retrieval_heads = 2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(116)
        net = ViesiModel(cfg).eval()
    net.configure_ngram_memory(**OPTIONS)
    return net


@pytest.mark.parametrize("prior,answer", [(b"7", b"7"), (b"1234", b"1234567"),
                                          (b"998243", b"998"), (b"333", b"33333")])
@torch.inference_mode()
def test_repeated_or_updated_variable_length_facts_through_stop_token(network, prior, answer):
    # The model sees the record terminator as an ordinary vocabulary ID.
    prompt = b" K=" + prior + b"# K=" + answer + b"# D=7123# ?K="
    ids = torch.tensor([list(prompt)])
    expected = answer + b"#"
    all_ids = torch.tensor([list(prompt + expected)])
    full = network(all_ids).logits
    changed = all_ids.clone()
    changed[:, len(prompt):] = ord("x")
    torch.testing.assert_close(network(changed).logits[:, :len(prompt)], full[:, :len(prompt)])
    initial = network.prefill(ids[:, :11], chunk_size=5)
    step = network.prefill(ids[:, 11:], cache=initial.cache, chunk_size=4)
    produced = []
    for index in range(len(expected)):
        torch.testing.assert_close(step.logits[:, -1], full[:, len(prompt) + index - 1],
                                   atol=3e-5, rtol=3e-5)
        token = step.logits[:, -1].argmax(-1, keepdim=True)
        produced.append(token.item())
        step = network.decode_one_token(token, step.cache)
    assert produced == list(expected)


@torch.inference_mode()
def test_missing_gram_adds_no_copy_or_score_bias_and_cache_cannot_change_policy(network):
    ids = torch.tensor([list(b"K=123# K=214# ?X=")])
    step = network.prefill(ids, chunk_size=4)
    network.configure_ngram_memory(**dict(OPTIONS, latest=False))
    with pytest.raises(ValueError, match="fresh cache"):
        network.decode_one_token(ids[:, -1:], step.cache)
    network.configure_ngram_memory()
    torch.testing.assert_close(step.logits, network(ids).logits[:, -1:], atol=3e-5, rtol=3e-5)


def test_latest_rejects_ambiguous_options():
    assert not NGramMemory().latest
    for overrides in (dict(latest=1), dict(min_matches=2), dict(window=1), dict(continuation_gain=2.)):
        with pytest.raises(ValueError, match="latest"):
            NGramMemory(**dict(OPTIONS, **overrides))
