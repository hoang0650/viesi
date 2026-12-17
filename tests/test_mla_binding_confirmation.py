"""Protocol invariants for the independent 4K confirmation suite."""
from collections import Counter
from hashlib import sha256
from itertools import product
import re

import pytest

from benchmarks.mla_binding_confirmation import HELD_OUT_NAMES, binding_case


CASES = tuple(product((10, 50, 90), range(4)))
NAME = re.compile(r"\b(?:" + "|".join(HELD_OUT_NAMES) + r")\b")


@pytest.mark.parametrize("depth,trial", CASES)
def test_confirmation_controls(depth, trial):
    prompts, targets = binding_case(depth, trial)
    a, _, b, _, _ = targets
    assert targets == (a, a, b, b, a) and a != b
    assert all(re.fullmatch("[1-9][0-9]{6}", value) for value in targets)
    assert all(isinstance(ids, list) and len(ids) == 4096 for ids in prompts)
    texts = [bytes(ids).decode("ascii") for ids in prompts]
    single, left, right, swapped_left, swapped_right = texts
    x, y = NAME.findall(left)[-1], NAME.findall(right)[-1]
    assert x != y and len(x) == len(y)
    assert NAME.findall(single) == [x, x] and re.findall(r"\d+", single) == [a]
    assert left.rfind("\n", 0, left.index(x)) + 1 == 4096 * depth // 100
    for text, expected in zip(texts, targets, strict=True):
        assert not re.search(r"  | \n|\n[ \n]", text) and text.endswith(": ")
        question = list(NAME.finditer(text))[-1]
        assert 7 <= len(text) - question.end() <= 22
        record = text.index(question.group())
        assert 3 <= text.index(expected) - record - len(question.group()) <= 18
        assert text[text.index(expected) - 1] == " "
    assert sorted(re.findall(r"\d+", left)) == sorted((a, b))
    assert sorted(NAME.findall(left)) == sorted((x, x, y))
    # Only the peer's record may differ in the single control.
    first = left.rfind("\n", 0, left.index(y)) + 1
    last = left.index("\n", left.index(y)) + 1
    assert left[:first] == single[:first] and left[last:] == single[last:]
    # Hold all other bytes constant when changing the question or swapping the digits.
    pivot = left.rindex(x)
    assert left[:pivot] + y + left[pivot + len(x):] == right
    for original, swapped in ((left, swapped_left), (right, swapped_right)):
        assert re.sub(r"\d+", lambda m: {a: b, b: a}[m.group()], original) == swapped


def test_confirmation_balance_and_fingerprint():
    assert len(set(HELD_OUT_NAMES)) == len(HELD_OUT_NAMES) == 24
    assert all(re.fullmatch("[a-z]{5,8}", word) for word in HELD_OUT_NAMES)
    words, codes, templates = set(), set(), Counter()
    digest = sha256()
    for depth in (10, 50, 90):
        balance, widths, prefixes = [], [], []
        for trial in range(4):
            prompts, targets = binding_case(depth, trial)
            for ids, target in zip(prompts, targets, strict=True):
                digest.update(bytes(ids))
                digest.update(target.encode("ascii"))
            left, right = (bytes(ids).decode("ascii") for ids in prompts[1:3])
            x, y = NAME.findall(left)[-1], NAME.findall(right)[-1]
            a, b = targets[0], targets[2]
            words.update((x, y))
            codes.update((a, b))
            widths.append(len(x))
            balance.append(left.index(x) < left.index(y))
            prefixes.append(next(i for i in range(7) if a[i] != b[i]))
            question = "\n".join(left.splitlines()[-2:]).replace(x, "{}")
            templates[question] += 1
        assert sum(balance) == 2 and sorted(widths) == [5, 6, 7, 8]
        assert sorted(prefixes) == [0, 0, 2, 3]
    assert words == set(HELD_OUT_NAMES) and len(codes) == 24
    assert sorted(templates.values()) == [2] * 6
    assert digest.hexdigest() == "68145ab369ec4e755a7e284b62f26b4f5dd956dbc60b9b59a4b07392303ac01b"


@pytest.mark.parametrize("depth,trial", [(11, 0), (10, -1), (50, 4)])
def test_unknown_confirmation_case(depth, trial):
    with pytest.raises(ValueError):
        binding_case(depth, trial)
