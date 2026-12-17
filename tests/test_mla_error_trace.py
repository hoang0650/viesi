"""First-error categories, free-generation replay and hook lifetime."""
import pytest
import torch

from benchmarks import mla_error_trace as trace
from benchmarks.bench_mla_scaling import PRIOR


@pytest.fixture
def model():
    net = trace.base.build("aligned", 101).eval()
    net.configure_ngram_memory(**PRIOR)
    return net


def test_categories_and_grouped_counts(model, monkeypatch):
    records = ("1234567", "1239999", "3456789", "9988776")
    ids = list(" ".join(records).encode())
    monkeypatch.setattr(trace, "four_record_case", lambda length, trial: ([ids] * 4, records))
    replies = iter([" 1230", "123", "3x", "xx", "1234567!", *records[1:], *records * 10])
    monkeypatch.setattr(trace.base, "greedy", lambda net, prompt: list(next(replies).encode()))
    replays = []

    def peak(net, prefix, token):
        replays.append((bytes(prefix[len(ids):]), token))
        return (2, 3, 17, 7)[len(replays) - 1]

    monkeypatch.setattr(trace, "_peak", peak)
    counts = trace.trace_errors(model)
    assert counts == dict(exact=43, shifted=1, competitor=1, correct_peak=1, outside=1, other=1, strict=10)
    assert replays == [(b" 123", ord("0")), (b"123", 256), (b"3", ord("x")), (b"", ord("x"))]


@torch.inference_mode()
def test_replay_checks_next_token_and_removes_hook(model, monkeypatch):
    ids = list(b"abcde1234 abcde")
    layer = model.layers[-1]["hybrid"].core
    # With flat QK scores, the first token supported by both grams wins.
    layer.q_kv.weight.zero_()
    before = dict(layer.q_kv._forward_hooks)
    token = model.prefill(torch.tensor([ids])).logits[0, -1].argmax().item()
    assert trace._peak(model, ids, token) == ids.index(ord("1"))
    with pytest.raises(RuntimeError, match="disagrees"):
        trace._peak(model, ids, token + 1)
    assert layer.q_kv._forward_hooks == before
    original = model.prefill

    def chunked(tokens, **kwargs):
        return original(tokens, chunk_size=8)

    monkeypatch.setattr(model, "prefill", chunked)
    with pytest.raises(RuntimeError, match="one full"):
        trace._peak(model, ids, token)
    assert layer.q_kv._forward_hooks == before

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(model, "prefill", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        trace._peak(model, ids, token)
    assert layer.q_kv._forward_hooks == before


def test_requires_unrotated_single_content_head_and_prior(model):
    layer = model.layers[-1]["hybrid"].core
    layer.global_retrieval_heads = 2
    with pytest.raises(ValueError, match="one final"):
        trace.trace_errors(model)
    layer.global_retrieval_heads = 1
    model.configure_long_context(long_context_rope=True)
    with pytest.raises(ValueError, match="no RoPE"):
        trace.trace_errors(model)
    model.configure_long_context(long_context_rope=False)
    model.configure_ngram_memory()
    with pytest.raises(ValueError, match="prior"):
        trace.trace_errors(model)


def test_timing_uses_identical_prompts_in_both_orders(model, monkeypatch):
    calls = []

    def timed(net, prompt, timings=None):
        if timings is not None:
            calls.append((bytes(prompt), net._ngram_memory.continuation_gain))
            timings["prefill"].append(.1)
            timings["decode"].extend([.02, .04])
            timings["cache_bytes"] = 42

    monkeypatch.setattr(trace.base, "greedy", timed)
    result = trace.paired_timing(model, PRIOR, dict(PRIOR, continuation_gain=6.))
    assert len(calls) == 48
    for i in range(0, 24, 2):
        assert calls[i][0] == calls[i + 1][0]
        assert calls[i:i+2] == calls[i+24:i+26][::-1]
        assert {calls[i][1], calls[i+1][1]} == {0., 6.}
    assert result["before"] == result["after"] == dict(
        prefills=24, cached_steps=48, median_prefill_ms=100, median_cached_step_ms=30, cache_bytes=42)
