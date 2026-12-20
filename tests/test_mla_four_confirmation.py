"""Structural checks only. Neither a model nor a tokenizer is required."""
from hashlib import sha256
from itertools import permutations
import re

import pytest

from benchmarks.mla_four_confirmation import _WORDS, four_record_case


@pytest.mark.parametrize("trial", range(12))
def test_four_confirmation_controls(trial):
    names = _WORDS[trial]
    prompts, targets = four_record_case(4096, trial)
    assert len(prompts) == len(targets) == len(names) == 4
    assert len(set(map(len, names))) == 1
    assert all(re.fullmatch("[a-z]{5,8}", word) for word in names)
    assert all(re.fullmatch("[1-9][0-9]{6}", code) for code in targets)
    controls = set()
    for ids, name, expected in zip(prompts, names, targets, strict=True):
        assert isinstance(ids, list) and len(ids) == 4096
        text = bytes(ids).decode("ascii")
        assert sorted(re.findall(r"\d+", text)) == sorted(targets)
        assert all(text.count(word) == 1 + (word == name) for word in names)
        start = text.index(name) + len(name)
        end = text.index(expected)
        assert 3 <= end - start <= 18 and text[end - 1] == " " and "\n" not in text[start:end]
        q = text.rindex(name)
        assert 7 <= len(text) - q - len(name) <= 22 and text.endswith(": ")
        controls.add(text[:q] + "{}" + text[q + len(name):])
    assert len(controls) == 1
    starts = sorted(text.rfind("\n", 0, text.index(word)) + 1 for word in names)
    bands = ((150, 560), (930, 1660), (2070, 2980), (3420, 3860))
    assert all(lo <= pos <= hi for pos, (lo, hi) in zip(starts, bands, strict=True))


def test_frozen_four_confirmation():
    words = [word for group in _WORDS for word in group]
    assert len(words) == 48 and not any(x in y for x, y in permutations(words, 2))
    digest, codes, orders = sha256(), set(), set()
    shared = 0
    for trial in range(12):
        prompts, targets = four_record_case(4096, trial)
        text = bytes(prompts[0]).decode("ascii")
        orders.add(tuple(sorted(range(4), key=lambda i: text.index(targets[i]))))
        shared += len({value[:2] for value in targets}) < 4
        codes.update(targets)
        for ids, target in zip(prompts, targets, strict=True):
            digest.update(bytes(ids))
            digest.update(target.encode("ascii"))
    assert len(codes) == 48 and len(orders) > 1 and 0 < shared < 12
    assert any(re.search(r"(\d)\1", code) for code in codes)
    assert digest.hexdigest() == "41d07b7f9c4866f720c790119f83fb922f908f7d0e350a22663c4512b240d46b"


@pytest.mark.parametrize("length,trial", [(8192, 0), (4096, -1), (4096, 12)])
def test_unknown_four_confirmation_case(length, trial):
    with pytest.raises(ValueError):
        four_record_case(length, trial)
