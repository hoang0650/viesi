from types import SimpleNamespace

import pytest
import torch

from benchmarks.bench_niah_1m import cases, compose, exact, measure, summarize


class CharTokenizer:
    eos_token_id = 0

    def get_vocab(self):
        return {"<|im_end|>": 1}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class CachedModel:
    def __init__(self, output):
        self.sequence = list(map(ord, output)) + [0]

    def _step(self, index):
        logits = torch.zeros(1, 1, 128)
        logits[..., self.sequence[index]] = 1
        return SimpleNamespace(logits=logits, cache=index)

    def prefill(self, inputs, chunk_size=None, num_logits_to_keep=1):
        assert inputs.shape == (1, 4096)
        assert chunk_size == 128 and num_logits_to_keep == 1
        return self._step(0)

    def decode_one_token(self, token, cache):
        assert token.item() == self.sequence[cache]
        return self._step(cache + 1)


def test_exact_length_at_six_contexts_and_three_depths():
    all_cases = list(cases())
    assert len(all_cases) == 18
    assert {length for length, *_ in all_cases} == {4096, 32768, 131072, 262144, 524288, 1048576}
    assert {depth for _, depth, *_ in all_cases} == {10, 50, 90}
    tokenizer = CharTokenizer()
    for length, depth, trial, seed in all_cases:
        ids, target, offset = compose(tokenizer, length, depth, seed)
        assert len(ids) == length
        assert abs(offset / length - depth / 100) < 0.05
        assert tokenizer.decode(ids[offset:offset + 50]).startswith(f"\nThe secret access code is {target}.")
        assert exact(" " + target + "\n", target) and not exact("answer " + target, target)
    assert len({seed for *_, seed in cases(trials=5)}) == 90


@pytest.mark.parametrize("output,passed", [("7350987", True), ("7350987x", False), ("", False)])
def test_cached_decode_count_eos_and_strict_scoring(output, passed):
    row = measure(CachedModel(output), CharTokenizer(), [7] * 4096, "7350987",
                  torch.device("cpu"), chunk_size=128)
    assert row["exact_match"] is passed
    assert row["decode_steps"] == len(output)  # first prediction excluded, terminal EOS counted
    assert row["response"] == output
    assert row["peak_allocated_gib"] is None and row["peak_reserved_gib"] is None
    assert row["prefill_seconds"] >= 0
    if output:
        assert row["decode_tok_s"] > 0
    else:
        assert row["decode_tok_s"] is None


def test_failures_are_visible_and_separate_from_scored_answers():
    assert summarize([{"status": "oom"}])["accuracy"] is None
    rows = [{"status": "measured", "exact_match": match} for match in (True, False)]
    assert summarize(rows + [{"status": "error"}]) == {
        "attempted": 3, "measured": 2, "passed": 1, "errors": 1, "accuracy": 0.5,
    }


def test_acceptance_uses_planned_denominator_and_strict_latency():
    from benchmarks.bench_niah_1m import acceptance_1m

    rows = [{"context_tokens": 1048576, "depth_pct": 10, "trial": i,
             "status": "measured", "exact_match": True, "prefill_seconds": 179.0}
            for i in range(2)]
    def evaluate(entries, device="cuda:0"):
        return acceptance_1m(entries, depths=[10], trials=2, max_prefill_seconds=180, device=device)

    assert evaluate(rows)["accepted"]
    assert not evaluate(rows[:1])["complete"]
    assert not evaluate([rows[0], rows[0]])["accepted"]
    assert not evaluate(rows, "cpu")["accepted"]
    assert not evaluate([rows[0], {**rows[1], "status": "oom"}])["accepted"]
    assert not evaluate([rows[0], {**rows[1], "prefill_seconds": 180.0}])["accepted"]
    assert not evaluate([rows[0], {**rows[1], "exact_match": False}])["accepted"]


def test_context_summary_separates_empty_wrong_and_correct_answers():
    from benchmarks.bench_niah_1m import summarize_contexts

    rows = [
        {"context_tokens": 4096, "depth_pct": 50, "trial": 0, "status": "measured",
         "exact_match": True, "generated_tokens": 7},
        {"context_tokens": 131072, "depth_pct": 50, "trial": 0, "status": "measured",
         "exact_match": False, "generated_tokens": 4},
        {"context_tokens": 1048576, "depth_pct": 50, "trial": 0, "status": "measured",
         "exact_match": False, "generated_tokens": 0},
    ]
    r = summarize_contexts(rows, lengths=[4096, 131072, 1048576], depths=[50], trials=1)
    assert r["longest_prefill_and_decode_completed"] == 1048576
    assert r["longest_nonempty_answer"] == 131072
    assert r["longest_any_exact"] == r["longest_all_exact"] == 4096
    missing = summarize_contexts(rows, lengths=[4096], depths=[50], trials=2)
    assert missing["longest_any_exact"] == 4096 and missing["longest_all_exact"] is None



def test_fixed_recall_gate_fails_on_one_bad_or_missing_depth_cell():
    from benchmarks.bench_niah_1m import (RECALL_LENGTHS, RECALL_DEPTHS, RECALL_TRIALS,
                                          recall_gate)
    rows = [{"context_tokens": length, "depth_pct": depth, "trial": trial,
             "status": "measured", "exact_match": trial != 0}
            for length, depth, trial, _ in cases(RECALL_LENGTHS, RECALL_DEPTHS, RECALL_TRIALS)]
    assert len(rows) == 24
    assert recall_gate(rows)["accepted"]
    assert not recall_gate(rows[:-1])["accepted"]
    assert not recall_gate(rows[:-1] + [rows[-2]])["accepted"]
    rows[-1]["exact_match"] = False
    assert not recall_gate(rows)["accepted"]


def test_fixed_recall_gate_requires_cuda_and_explicit_matching_rope(tmp_path):
    from benchmarks.bench_niah_1m import main
    for args in (["--device", "cpu", "--long-context-rope"], ["--device", "cuda:0"]):
        with pytest.raises(SystemExit, match="2"):
            main(["--checkpoint-dir", str(tmp_path), "--output", str(tmp_path / "report.json"),
                  "--recall-gate-4k-32k", *args])


def test_fixed_gates_do_not_trim_incorrect_output_to_an_exact_prefix(tmp_path, capsys):
    from benchmarks.bench_niah_1m import main

    # Truncating right after seven digits can hide an incorrect continuation.
    def score(budget):
        return measure(CachedModel("7350987x"), CharTokenizer(), [7] * 4096, "7350987",
                       torch.device("cpu"), max_new_tokens=budget, chunk_size=128)["exact_match"]

    assert score(7) and not score(12)
    for args in (["--recall-gate-4k-32k", "--long-context-rope"],
                 ["--recall-holdout-4k-32k", "--no-long-context-rope"],
                 ["--require-1m-prefill-under", "180"]):
        with pytest.raises(SystemExit, match="2"):
            main(["--checkpoint-dir", str(tmp_path), "--output", str(tmp_path / "report.json"),
                  "--max-new-tokens", "7", *args])
        assert "12" in capsys.readouterr().err
