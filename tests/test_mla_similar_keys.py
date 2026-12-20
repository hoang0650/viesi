"""Check the one-letter controls and frozen bytes without model inference."""
from hashlib import sha256
import re

import pytest

from benchmarks.mla_similar_keys import _WORDS, four_record_case


@pytest.mark.parametrize("trial", range(12))
def test_similar_key_controls(trial):
    words = _WORDS[trial]
    prompts, codes = four_record_case(4096, trial)
    assert len(prompts) == len(codes) == len(words) == 4
    assert all(re.fullmatch("[a-z]{5}", word) for word in words)
    assert all(re.fullmatch("[1-9][0-9]{6}", code) for code in codes)
    shared = 2 if trial % 2 else 0
    assert len({code[:shared] for code in codes}) == 1
    assert len({code[shared] for code in codes}) == 4

    # All distinguishing letters occupy the same column, including in the question.
    column, = [i for i, chars in enumerate(zip(*words, strict=True)) if len(set(chars)) > 1]
    assert column in ((4,), (0,), (1, 2, 3))[trial // 4]
    assert len({word[column] for word in words}) == 4
    controls, positions = set(), []
    for ids, word, code in zip(prompts, words, codes, strict=True):
        assert isinstance(ids, list) and len(ids) == 4096
        text = bytes(ids).decode("ascii")
        assert sorted(re.findall(r"\d+", text)) == sorted(codes)
        assert all(text.count(w) == 1 + (word == w) for w in words)
        first, last = text.index(word), text.rindex(word)
        positions.append(text.rfind("\n", 0, first) + 1)
        gap = text[first + len(word):text.index(code)]
        assert 3 <= len(gap) <= 18 and gap.endswith(" ") and "\n" not in gap
        assert 7 <= len(text) - last - len(word) <= 22 and text.endswith(": ")
        pivot = last + column
        controls.add((pivot, text[:pivot], text[pivot + 1:]))
    assert len(controls) == 1
    bands = ((150, 560), (930, 1660), (2070, 2980), (3420, 3860))
    assert all(lo <= pos <= hi for pos, (lo, hi) in zip(sorted(positions), bands, strict=True))


def test_frozen_similar_keys():
    assert len({word for group in _WORDS for word in group}) == 48
    digest, values = sha256(), set()
    for trial in range(12):
        prompts, codes = four_record_case(4096, trial)
        values.update(codes)
        for ids, code in zip(prompts, codes, strict=True):
            digest.update(bytes(ids))
            digest.update(code.encode("ascii"))
    assert len(values) == 48
    assert digest.hexdigest() == "e8793d591ff059e73722192f03321640cf491c2ebe4b4911b3b09d69f6ed7bc2"


@pytest.mark.parametrize("length,trial", [(2048, 0), (4096, -1), (4096, 12)])
def test_similar_keys_reject_unregistered_cases(length, trial):
    with pytest.raises(ValueError):
        four_record_case(length, trial)
