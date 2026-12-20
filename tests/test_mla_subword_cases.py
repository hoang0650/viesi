"""Validate source positions separately from generated-answer accuracy."""
import os
import re
from types import SimpleNamespace

import pytest

from benchmarks import mla_four_confirmation, mla_similar_keys, mla_subword_cases as cases


def test_rejects_wrong_tokenizer_before_parsing():
    with pytest.raises(ValueError, match="SHA256"):
        cases.load_tokenizer(__file__)


def test_coverage_counts_prompts_by_source_position(monkeypatch):
    # Shared first digits must not count as hits at other positions. The four
    # prompts respectively activate target, target+rival, rival, and neither.
    codes = ("1234567", "1234568", "1234569", "1234570")
    records = "".join(key + code for key, code in zip("ABCD", codes, strict=True))
    prompts = [list((records + q.rjust(4096 - len(records))).encode("ascii"))
               for q in ("Axxx", "BCxx", "Dxxx", "xxxx")]
    monkeypatch.setattr(cases, "four_record_case", lambda *_: (prompts, codes))
    tok = SimpleNamespace(decode=lambda ids: bytes(ids).decode("ascii"),
                          encode=lambda text, **kw: SimpleNamespace(char_to_token=int))
    result = cases.coverage(tok, False, dict(order=1, window=4))
    assert result == dict(prompts=48, active_target=24, active_rival=24, isolated_target=12)


@pytest.fixture(scope="module")
def tokenizer():
    path = os.getenv("VIESI_QWEN_TOKENIZER")
    if not path:
        pytest.skip("Set VIESI_QWEN_TOKENIZER to the pinned local tokenizer.json")
    return cases.load_tokenizer(path)


@pytest.mark.parametrize("similar", [False, True])
def test_registers_round_trip_at_original_depths(tokenizer, similar):
    suite = mla_similar_keys if similar else mla_four_confirmation
    for trial in range(suite.TRIALS):
        original, expected = suite.four_record_case(4096, trial)
        prompts, codes = cases.four_record_case(tokenizer, trial, similar)
        assert codes == expected and len(prompts) == 4
        bodies = set()
        for raw, ids in zip(original, prompts, strict=True):
            source = bytes(raw).decode("ascii")
            lines = source.splitlines(keepends=True)
            question = "".join(lines[9:])
            text = tokenizer.decode(ids)
            encoded = tokenizer.encode(text, add_special_tokens=False)
            assert len(ids) == 4096 and encoded.ids == ids
            assert text.endswith(lines[8] + question)
            assert re.findall(r"\d+", text) == re.findall(r"\d+", source)
            for record in lines[1:8:2]:
                assert encoded.char_to_token(text.index(record)) == source.index(record)
            body = text[:-len(question)]
            bodies.add(re.sub(r"The stage was (?:still )?very quiet\.", "The stage was quiet.", body))
        assert len(bodies) == 1


@pytest.mark.parametrize("similar", [False, True])
def test_native_qwen_first_digit_coverage(tokenizer, similar):
    for order, minimum, hits in ((4, 2, 0), (1, 1, 48)):
        options = dict(order=order, window=36, min_matches=minimum, gain=5., continuation_gain=6.)
        result = cases.coverage(tokenizer, similar, options)
        assert result == dict(prompts=48, active_target=hits, active_rival=0, isolated_target=hits)
