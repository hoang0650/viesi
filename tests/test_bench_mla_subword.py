"""Offline controls for the compact-token runner. No weights or tokenizer download."""
import json
import random
import string
from types import SimpleNamespace

import pytest
import torch

from benchmarks import bench_mla_subword as bench


class SparseIds:
    """Deterministic IDs outside the compact table, with Qwen's EOS and digit IDs."""

    def token_to_id(self, text):
        return 151645 if text == "<|im_end|>" else None

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) - 33 if c.isdigit() else 50000 + ord(c) for c in text])

    def decode(self, ids, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(i + 33 if 15 <= i <= 24 else i - 50000) for i in ids)


def test_compact_ids_are_injective_stable_and_bounded():
    tok = bench.CompactTokens(SparseIds())
    # Include native zero, EOS and distinct IDs with identical low bits.
    native = [151645, 0, 1024, 2048, 23268, 0, 151645, 23268]
    compact = tok.remap(native)
    assert compact[0] == tok.eos_token_id == 0
    assert [tok.original[i] for i in compact] == native
    assert tok.encode("1234567") == tok.remap(list(range(16, 23)))
    assert tok.decode(tok.encode("apple 1234567")) == "apple 1234567"
    tok.remap(range(60000, 60000 + tok.vocab_size - len(tok.original)))
    assert len(set(tok.original)) == len(tok.compact) == 1024
    with pytest.raises(ValueError, match="exhausted"):
        tok.remap([150000])
    assert tok.remap(native[::-1]) == compact[::-1]


def test_greedy_keeps_unused_winner_until_compact_eos():
    tok = bench.CompactTokens(SparseIds())
    digits = tok.encode("1234567")
    # Byte EOS (256) is a valid output row in this wider softmax.
    winners = iter([*digits, 256, tok.eos_token_id])

    def step(*args, **kwargs):
        logits = torch.zeros(1, 1, tok.vocab_size)
        logits[..., next(winners)] = 1
        return SimpleNamespace(logits=logits, cache=None)

    model = SimpleNamespace(prefill=step, decode_one_token=step)
    out = bench.base.greedy(model, [1], eos_token_id=tok.eos_token_id)
    assert out == [*digits, 256]
    assert not bench.base.exact(tok.decode(out), "1234567")


@pytest.mark.parametrize("varied,seed", [(False, 401), (True, 401), (True, 1972)])
def test_original_byte_batch_and_rng_stream_are_unchanged(varied, seed):
    base = bench.base
    reference, current = random.Random(seed), random.Random(seed)
    alphabet = string.ascii_letters + "    ,?!.\n: "
    # Original implementation sampled the string before converting it to bytes.
    rows = (base.format_needle(base.Bytes(), list("".join(reference.choices(alphabet, k=128)).encode()),
                               "passkey", reference, align=True, varied_passkeys=varied) for _ in range(8))
    expected = next(base.micro_batches(rows, 8))
    actual = base.stage2_examples(current, varied=varied)
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert reference.getstate() == current.getstate()


def test_compact_stage_keeps_source_alignment_and_eos():
    tok = bench.CompactTokens(SparseIds())
    ids, labels, weights, pairs = bench.base.stage2_examples(random.Random(401), True, tok)
    assert ids.shape == (8, 128) and (ids[:, -1] == tok.eos_token_id).all()
    assert torch.equal(ids.gather(1, pairs[..., 1]), labels.gather(1, pairs[..., 0]))
    assert weights[:, -9:].eq(8.).all() and labels[:, :-9].eq(-100).all()
    assert all(tok.decode(row).isdigit() for row in ids[:, -8:-1].tolist())


def test_runner_reuses_weights_and_prompts_and_scores_generation(monkeypatch, tmp_path):
    monkeypatch.setenv("VIESI_SSM_BACKEND", "pytorch")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(bench.base, "reset_ssm_backend_cache", lambda: None)
    monkeypatch.setattr(bench.cases, "load_tokenizer", lambda path: SparseIds())
    monkeypatch.setattr(bench, "TRIALS", 1)
    codes = ("1234567", "2345678", "3456789", "4567890")
    stages, inputs = [], {4: [], 1: []}
    with torch.random.fork_rng(devices=[]):
        model = bench.base.build("aligned", 73, bench.CompactTokens.vocab_size).eval()
    weights = {k: v.clone() for k, v in model.state_dict().items()}

    def train(variant, seed, steps, recipe, *, tokenizer, **kwargs):
        assert (variant, seed, recipe) == ("aligned", 73, "varied-passkey")
        if stages:
            assert kwargs == dict(initial=model, data_seed=1972, lr=.0005)
            assert tokenizer is stages[0][0]
        else:
            assert not kwargs and len(tokenizer.original) == 1
        stages.append((tokenizer, steps))
        tokenizer.encode("0123456789")
        stats = dict(parameters=1, train_tokens=steps * 1024, median_train_tok_s=50)
        return model, {codes[len(stages) - 1]}, stats

    def records(tok, trial, similar):
        assert [steps for _, steps in stages] == [500, 200]
        return [[70000 + int(similar)] * 4095 + [80000 + i] for i in range(4)], codes

    def greedy(net, ids, timings, *, eos_token_id):
        assert net is model and eos_token_id == 0
        calls = inputs[net._ngram_memory.order]
        if not calls:
            for k, v in net.state_dict().items():
                assert torch.equal(weights[k], v)
        calls.append(tuple(ids))
        timings["prefill"].append(.1)
        timings["cache_bytes"] = 100
        tok = stages[0][0]
        # Even a correct seven-digit prefix followed by an unused winner must fail.
        i = (len(calls) - 1) % 4
        return tok.encode(codes[i]) + ([tok.vocab_size - 1] if i else [])

    monkeypatch.setattr(bench.base, "train", train)
    monkeypatch.setattr(bench.base, "greedy", greedy)
    monkeypatch.setattr(bench.cases, "four_record_case", records)
    monkeypatch.setattr(bench.cases, "coverage", lambda *_: dict(prompts=4, isolated_target=4))
    output = tmp_path / "result.json"
    bench.main(["--tokenizer", "offline", "--seeds", "73", "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert not report["checkpoint_gate_eligible"]
    assert inputs[4] == inputs[1] and len(inputs[1]) == 20
    run, = report["runs"]
    assert run["train_ids"] == 11 < run["all_ids"] < 1024
    for mode in ("four_gram", "unigram"):
        for suite in ("theatre", "similar"):
            assert report["coverage"][mode][suite]["isolated_target"] == 4
            scores = run[mode][suite]
            assert scores["exact"] == 1 and scores["strict"] == 0
            assert scores["seen_test_values"] == 2 and scores["prompts"] == 4
        assert run[mode]["inline"]["prompts"] == 12
