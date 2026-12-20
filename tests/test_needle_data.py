import itertools
import random
import re
from collections import Counter

import numpy as np
import pytest

from scripts.qwen3_to_viesi.needle_data import format_needle, mix_needles, needle_batches, needle_kind


class Chars:
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def __len__(self):
        return 65536


@pytest.mark.parametrize("kind", ("passkey", "mqar"))
def test_retrieval_only_supervises_query_and_answer(kind):
    ids, labels, weights = format_needle(Chars(), [ord(".")] * 4096, kind, random.Random(18))
    first_unmasked = next(i for i, label in enumerate(labels) if label != -100)
    first_answer = weights.index(8.0)
    assert 0 < first_unmasked < first_answer < len(ids) == len(labels) == len(weights) == 4096
    assert labels[:first_unmasked] == [-100] * first_unmasked
    assert labels[first_unmasked:] == ids[first_unmasked:]
    assert weights[:first_unmasked] == [0.0] * first_unmasked
    assert weights[first_unmasked:first_answer] == [1.0] * (first_answer - first_unmasked)
    assert weights[first_answer:] == [8.0] * (len(weights) - first_answer)
    assert ids[-1] == Chars.eos_token_id
    assert ids[first_answer - 1] == ord(":")
    evidence = "".join(map(chr, ids[:first_unmasked]))
    query = "".join(map(chr, ids[first_unmasked:first_answer]))
    answer = "".join(map(chr, ids[first_answer:-1])).split()
    assert "Archive exhibit" not in evidence and "Lab equipment dossier" not in evidence
    if kind == "mqar":
        lookup = dict(re.findall(r"Index entry (R\d+): (\d+)", evidence))
        requested = re.findall(r"R\d+", query)
        assert 2 <= len(requested) <= 4
        assert answer == [lookup[key] for key in requested]
    else:
        assert len(answer) == 1 and re.fullmatch(r"\d{7}", answer[0])
        assert answer[0] in evidence


def test_stage2_mixer_replays_sharded_stream_and_keeps_documents():
    source = [([ord("a") + i % 26] * 4096, [ord("a") + i % 26] * 4096) for i in range(40)]
    seed = 131
    serial = list(mix_needles(Chars(), source, seed=seed))
    size = 3
    shards = [iter(mix_needles(Chars(), source[rank::size], rank=rank, world=size, seed=seed))
              for rank in range(size)]
    for idx, example in enumerate(serial):
        assert example == next(shards[idx % size])
        ids, labels, weights = example
        if needle_kind(idx, seed) == "document":
            assert (ids, labels) == source[idx]
            assert weights == [1.0] * 4096
        else:
            assert min(weights) == 0 and max(weights) == 8
    for start in (0, 20):
        mix = Counter(needle_kind(i, seed) for i in range(start, start + 20))
        assert mix == {"document": 10, "passkey": 5, "mqar": 5}


def test_raw_packed_blocks_and_invalid_weights(tmp_path):
    path = tmp_path / "records.bin"
    np.asarray([ord("x")] * 4096, dtype="<u4").tofile(path)
    examples = list(itertools.islice(needle_batches(Chars(), path, 4096, needle_loss_weight=2.5), 20))
    assert {max(weights) for _, _, weights in examples} == {1.0, 2.5}
    for weight in (float("nan"), float("inf"), 0):
        with pytest.raises(ValueError, match="needle_loss_weight"):
            format_needle(Chars(), [ord(".")] * 4096, "passkey", random.Random(18),
                          needle_loss_weight=weight)


@pytest.mark.parametrize("varied", [False, True])
def test_first_400_synthetic_examples_are_disjoint_from_fixed_probes(varied):
    """Check generated records and questions, without making claims about external corpora."""
    from benchmarks.bench_niah_1m import (
        RECALL_DEPTHS, RECALL_LENGTHS, RECALL_SEED, RECALL_TRIALS, cases, holdout_passkey,
    )
    from scripts.qwen3_to_viesi.recall_probe import PROBE_LENGTH, compose, scenarios

    tokenizer = Chars()
    inline = [compose(tokenizer, PROBE_LENGTH, depth, seed) for depth, _, seed in scenarios()]
    holdout = [holdout_passkey(tokenizer, size, depth, seed) for size, depth, _, seed in
               cases(RECALL_LENGTHS, RECALL_DEPTHS, RECALL_TRIALS, RECALL_SEED)]
    assert len(inline) == 12 and len(holdout) == 24
    reserved = {key for _, key, _ in inline + holdout}
    assert len(reserved) == 36
    questions = {"".join(map(chr, ids)).rstrip().rsplit("\n", 2)[-2]
                 for ids, _, _ in inline + holdout}
    assert len(questions) == 3

    # 100 steps at four 4K examples/step. The test filler contains no numbers.
    filler = [ord(".")] * 4096
    pairs = itertools.repeat((filler, filler), 400)
    synthetic = 0
    for ids, labels, weights in mix_needles(tokenizer, pairs, varied_passkeys=varied):
        if labels == ids:
            continue
        synthetic += 1
        prompt = "".join(map(chr, ids[:weights.index(8.)]))
        assert reserved.isdisjoint(re.findall(r"\d{7}", prompt))
        assert all(question not in prompt for question in questions)
    assert synthetic == 200
