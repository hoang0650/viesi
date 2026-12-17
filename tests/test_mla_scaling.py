"""A fixed-position copier must fail the four-record diagnostic."""
import re

import torch

from benchmarks import bench_mla_scaling as scaling


def test_first_record_copier_fails_grouped_recall(monkeypatch):
    def first_record(net, ids, timings):
        timings["prefill"].append(.1)
        timings["decode"].append(.01)
        timings["cache_bytes"] = 456
        return list(re.search(rb"[0-9]{7}", bytes(ids)).group())

    monkeypatch.setattr(scaling.base, "greedy", first_record)
    _, targets = scaling.four_record_case(4096, 0)
    row = scaling.evaluate(None, set(targets), 4096)
    assert row["prompts"] == 60
    assert row["single_correct"] == 12
    assert row["single_by_depth"] == {"10": 4, "50": 4, "90": 4}
    assert row["correct_by_record_order"] == [12, 0, 0, 0]
    assert row["four_record_correct"] == 12
    assert row["all_four_correct"] == 0
    assert row["seen_test_values"] == 4
    assert row["cache_bytes"] == 456
    assert row["median_prefill_ms"] == 100
    assert row["median_cached_step_ms"] == 10


def test_4k_suffix_matches_odd_chunks_and_cached_step():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = scaling.base.build("aligned", 73).eval()
        model.configure_ngram_memory(**scaling.PRIOR)
        parity = scaling.cache_parity(model, 4096)
        assert parity["same_argmax"]
        assert parity["max_abs_error"] < 1e-4
    finally:
        torch.set_num_threads(threads)
