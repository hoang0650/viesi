"""CPU checks for opt-in, query-dependent two-record supervision."""
import itertools
import random
import re

import numpy as np
import pytest
import torch

from benchmarks.bench_mla_retrieval import Bytes
from benchmarks.mla_binding_cases import HELD_OUT_NAMES
from benchmarks.mla_binding_confirmation import HELD_OUT_NAMES as CONFIRMATION_NAMES
from scripts.qwen3_to_viesi import distill_e2e as stage
from scripts.qwen3_to_viesi.needle_data import format_paired_needles, mix_needles, needle_kind


def _check_byte_pair(pair, weight):
    prompts = [bytes(ids[:-9]) for ids, *_ in pair]
    diff = [i for i, (a, b) in enumerate(zip(*prompts, strict=True)) if a != b]
    assert diff == list(range(diff[0], diff[0] + 5))
    assert 5 <= len(prompts[0]) - diff[-1] - 1 <= 22
    names = [text[diff[0]:diff[-1] + 1].decode() for text in prompts]
    assert len(set("".join(names))) == 10
    assert all(re.fullmatch("[a-z]{5}", name) for name in names)
    assert set(names).isdisjoint((*HELD_OUT_NAMES, *CONFIRMATION_NAMES, "amber", "ivory"))
    assert pair[0][0][-8:-1] != pair[1][0][-8:-1]
    records = []
    for name, (ids, labels, weights, pairs) in zip(names, pair, strict=True):
        assert labels == [-100] * (len(ids) - 9) + ids[-9:]
        assert weights == [0.] * (len(ids) - 9) + [weight] * 9
        assert ids[-1] == Bytes.eos_token_id and re.fullmatch(rb" [1-9]\d{6}", bytes(ids[-9:-1]))
        src = pairs[0][1]
        assert pairs == [(len(ids) - 8 + j, src + j) for j in range(7)]
        assert ids[src:src+7] == ids[-8:-1] and src + 7 < diff[0]
        prefix = bytes(ids[:src]).rsplit(b"\n", 1)[-1].decode()
        assert 1 <= len(prefix) - prefix.index(name) - 5 <= 18
        records.append(prefix.replace(name, "{}"))
    assert records[0] == records[1]
    return records[0], prompts[0][diff[-1] + 1:]


def test_two_distinct_lookups_share_both_records_and_only_the_answer_is_supervised():
    templates, suffixes, first_is_earlier = set(), set(), set()
    for seed in range(100):
        filler = list(b"01234567" * 16)
        plain = format_paired_needles(Bytes(), filler, random.Random(seed), needle_loss_weight=3.5)
        pair = format_paired_needles(Bytes(), filler, random.Random(seed), align=True, needle_loss_weight=3.5)
        assert plain == tuple(example[:3] for example in pair)
        assert all(len(example[0]) == 128 for example in pair)
        template, suffix = _check_byte_pair(pair, 3.5)
        templates.add(template)
        suffixes.add(suffix)
        first_is_earlier.add(pair[0][3][0][1] < pair[1][3][0][1])
    assert len(templates) >= 5 and len(suffixes) >= 10 and len(first_is_earlier) == 2


class BPE:
    """Variable-length names and digit groups with a fused leading space."""
    eos_token_id = 0

    def __init__(self):
        self.queries = 0

    def encode(self, text, add_special_tokens=False):
        self.queries += int(text.endswith(":"))
        pieces = re.findall(r" [a-m][a-z]| ?[1-9]\d{0,2}| ?0|[\s\S]", text)
        return [int.from_bytes(piece.encode(), "big") for piece in pieces]


def test_bpe_retries_are_deterministic_and_preserve_absolute_source_offsets():
    tok = BPE()
    for seed in range(40):
        pair = format_paired_needles(tok, [2] * 128, random.Random(seed), align=True)
        plain = format_paired_needles(BPE(), [2] * 128, random.Random(seed))
        assert plain == tuple(example[:3] for example in pair)
        assert pair[0][2].index(8.) == pair[1][2].index(8.)
        for ids, labels, weights, pairs in pair:
            start = weights.index(8.)
            assert len(ids) == 128 and labels == [-100] * start + ids[start:]
            assert [d for d, _ in pairs] == list(range(start, 127))
            assert all(s < start and ids[s] == labels[d] for d, s in pairs)
    assert tok.queries > 80  # At least one candidate pair had unequal token counts.


def test_impossible_pair_fails_closed_after_bounded_retries():
    tok = BPE()
    with pytest.raises(ValueError, match="Could not fit"):
        format_paired_needles(tok, [2] * 8, random.Random(8))
    assert 0 < tok.queries <= 128


def test_first_400_paired_mix_slots_have_no_fixed_probe_questions_or_values():
    from benchmarks.bench_niah_1m import (
        RECALL_DEPTHS, RECALL_LENGTHS, RECALL_SEED, RECALL_TRIALS, cases, holdout_passkey,
    )
    from scripts.qwen3_to_viesi.recall_probe import PROBE_LENGTH, compose, scenarios

    tok = Bytes()
    probes = [compose(tok, PROBE_LENGTH, d, s) for d, _, s in scenarios()]
    probes.extend(holdout_passkey(tok, size, d, s) for size, d, _, s in
                  cases(RECALL_LENGTHS, RECALL_DEPTHS, RECALL_TRIALS, RECALL_SEED))
    questions = {bytes(ids).rstrip().rsplit(b"\n", 2)[-2] for ids, _, _ in probes}
    values = {code.encode() for _, code, _ in probes}
    filler = [46] * PROBE_LENGTH
    stream = mix_needles(tok, itertools.repeat((filler, filler), 400), paired_passkeys=True)
    for ids, labels, weights in stream:
        if ids != labels:
            prompt = bytes(ids[:weights.index(8.)])
            assert values.isdisjoint(re.findall(rb"\d{7}", prompt))
            assert all(question not in prompt for question in questions)


@pytest.mark.parametrize("varied", [False, True])
def test_pair_slots_reconstruct_across_ranks_and_keep_every_other_example(varied):
    # Different input documents at every slot, including the two on different ranks.
    source = [([65 + i % 26] * 512,) * 2 for i in range(60)]
    options = dict(seed=42, align=True, varied_passkeys=varied)
    regular = list(mix_needles(Bytes(), source, **options))
    serial = list(mix_needles(Bytes(), source, paired_passkeys=True, **options))
    for start in range(0, 60, 20):
        slots = [i for i in range(start, start + 20) if needle_kind(i, 42) == "passkey"]
        assert [i for i in range(start, start + 20) if regular[i] != serial[i]] == slots[:2]
        _check_byte_pair([serial[i] for i in slots[:2]], 8.)
    for rank in range(3):
        shard = mix_needles(Bytes(), source[rank::3], rank=rank, world=3, paired_passkeys=True, **options)
        assert list(shard) == serial[rank::3]


def test_cli_flag_is_absent_by_default_and_microbatch_replay_can_split_a_pair(tmp_path, monkeypatch):
    class LocalBytes(Bytes):
        def __len__(self):
            return 257

    data = tmp_path / "packed.bin"
    np.repeat(np.arange(65, 85, dtype="<u4"), 4096).tofile(data)
    argv = ["--checkpoint", "base", "--dcp", "source", "--output", "out",
            "--data", str(data), "--micro-batch-size", "2", "--seed", "12"]
    runs = []
    monkeypatch.setattr(stage, "validate_stage", lambda *a, **kw: None)
    monkeypatch.setattr(stage, "train", lambda args, name, stream, *a, **kw: runs.append((args, stream)))
    stage.main(argv)
    stage.main([*argv, "--paired-passkeys"])
    assert "paired_passkeys" not in vars(runs[0][0])
    args, stream = runs[1]
    assert args.paired_passkeys is True
    # Seed 12 puts the two members at global indices 3 and 4, across this cursor.
    batches = list(stream(LocalBytes(), 0, 1))
    resumed = list(itertools.islice(stream(LocalBytes(), 0, 1), 2, None))
    torch.testing.assert_close(resumed, batches[2:], rtol=0, atol=0)
    a, b = batches[1][0][1, :-9], resumed[0][0][0, :-9]
    assert a.numel() == b.numel() == 4096 - 9 and (a != b).sum() == 5
