"""CPU reader optimizations must preserve causal history and rendered predictions."""
import pytest
import torch

from benchmarks import bench_mla_reader_cost as cost
from benchmarks.bench_mla_scaling import CONTINUATION, base
from viesi.model.ngram_memory import NGramMemory


@pytest.mark.parametrize("order,limit", [(1, 2**40), (2, 2**31 - 1), (4, 32767),
                                        (4, 32768), (4, 2**35), (7, 511), (9, 10)])
def test_sort_and_overflow_fallback_match_chronological_lookup(order, limit):
    part = [1, limit, 2, 0, 3, 4, 5, 1, 8, 9]
    ids = torch.tensor([part + part + part, part[::-1] * 3])
    original = ids.clone()
    for source in (ids, ids - 1):
        starts = NGramMemory(order=order).links(source)
        for row, links in zip(source.tolist(), starts.tolist(), strict=True):
            history = {}
            for i, link in enumerate(links):
                if i + 1 < order:
                    assert link == -1
                    continue
                gram = tuple(row[i + 1 - order:i + 1])
                past = history.setdefault(gram, [])
                assert link == (past[0] + 1 if len(past) == 1 else -1)
                past.append(i)
    assert torch.equal(ids, original)


@torch.inference_mode()
@pytest.mark.parametrize("keep", [0, 1, 5, 13])
def test_only_requested_suffix_reaches_terminal_projection_and_ffn(keep):
    net = base.build("aligned", 73).eval()
    net.configure_long_context(long_context_rope=True)
    net.configure_ngram_memory(**CONTINUATION)
    ids = torch.tensor([list(b"alpha 123. read alpha 12"), list(b"delta 789. read delta 78")])
    full = net(ids).logits
    terminal = net.layers[-1]
    rows, ff = [], []
    a = terminal["hybrid"].core.o_proj.register_forward_pre_hook(lambda m, args: rows.append(args[0].size(1)))
    b = terminal["mod_moe"].dense.register_forward_pre_hook(lambda m, args: ff.append(args[0].size(1)))
    try:
        prefill = net.prefill(ids[:, :-1], chunk_size=7, num_logits_to_keep=keep)
    finally:
        a.remove()
        b.remove()
    assert sum(rows) == sum(ff) == keep
    assert prefill.cache.hybrid[-1].length == ids.size(1) - 1
    torch.testing.assert_close(prefill.logits, full[:, -1-keep:-1], atol=3e-5, rtol=3e-5)
    step = net.decode_one_token(ids[:, -1:], prefill.cache)
    torch.testing.assert_close(step.logits, full[:, -1:], atol=3e-5, rtol=3e-5)


def test_cost_comparison_fails_on_different_generation(monkeypatch):
    a, b = [base.build("aligned", 7).eval() for _ in range(2)]
    monkeypatch.setattr(cost.scaling, "four_record_case", lambda *_: ([[1, 2, 3]] * 4, ["001"] * 4))
    monkeypatch.setattr(base, "greedy", lambda net, *args: [1] if net is a else [2])
    with pytest.raises(AssertionError, match="Different greedy"):
        cost.compare(a, b, 4096)
