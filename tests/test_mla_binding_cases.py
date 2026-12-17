"""The binding probe is a fixed diagnostic. Its generator requires no model."""
from collections import Counter
from hashlib import sha256
import re

import pytest

from benchmarks.mla_binding_cases import HELD_OUT_NAMES, binding_case


CASES = [(depth, trial) for depth in (10, 50, 90) for trial in range(4)]
NAME = re.compile(r"\b(?:" + "|".join(HELD_OUT_NAMES) + r")\b")


@pytest.mark.parametrize("depth,trial", CASES)
def test_binding_counterfactuals(depth, trial):
    prompts, targets = binding_case(depth, trial)
    a, _, b, _, _ = targets
    assert targets == (a, a, b, b, a) and a != b
    assert all(re.fullmatch(r"[1-9]\d{6}", value) for value in targets)
    assert all(isinstance(ids, list) and len(ids) == 4096 for ids in prompts)
    single, left, right, swap_left, swap_right = (bytes(ids).decode("ascii") for ids in prompts)
    first, second, query = NAME.finditer(left)
    anchor, peer = (first, second) if first.group() == query.group() else (second, first)
    assert anchor.group() == query.group() != peer.group()
    assert left.rfind("\n", 0, anchor.start()) + 1 == 4096 * depth // 100
    assert 7 <= len(left) - query.end() <= 22 and left.endswith(": ")
    assert sorted(re.findall(r"\d+", left)) == sorted((a, b))
    for name, value in ((anchor, a), (peer, b)):
        offset = left.index(value)
        assert 3 <= offset - name.end() <= 18 and left[offset - 1] == " "

    # Removing the peer changes only its line. Changing the query changes only its name.
    start = left.rfind("\n", 0, peer.start()) + 1
    end = left.index("\n", peer.end()) + 1
    assert single[:start] == left[:start] and single[end:] == left[end:]
    assert NAME.findall(single) == [anchor.group()] * 2
    assert re.findall(r"\d+", single) == [a]
    assert left[:query.start()] + peer.group() + left[query.end():] == right
    for original, swapped in ((left, swap_left), (right, swap_right)):
        assert re.sub(r"\d+", lambda m: {a: b, b: a}[m.group()], original) == swapped


def test_frozen_binding_design():
    assert len(set(HELD_OUT_NAMES)) == len(HELD_OUT_NAMES) == 12
    assert all(re.fullmatch("[a-z]{5}", name) for name in HELD_OUT_NAMES)
    roles = [[], []]
    orders, overlaps, prefixes, templates = Counter(), Counter(), Counter(), Counter()
    codes = set()
    digest = sha256()
    for depth, trial in CASES:
        prompts, targets = binding_case(depth, trial)
        for ids, target in zip(prompts, targets, strict=True):
            digest.update(bytes(ids))
            digest.update(target.encode("ascii"))
        codes.update(targets)
        left, right = (bytes(ids).decode("ascii") for ids in prompts[1:3])
        a, b = NAME.findall(left)[-1], NAME.findall(right)[-1]
        roles[0].append(a)
        roles[1].append(b)
        orders[depth] += left.index(a) < left.index(b)
        overlaps[depth] += bool(set(a) & set(b))
        prefixes[depth] += targets[0][:2] == targets[2][:2]
        record = next(line for line in left.splitlines() if targets[0] in line)
        templates[record.replace(a, "{}").replace(targets[0], "{}"), left.splitlines()[-1]] += 1
    assert all(sorted(role) == list(HELD_OUT_NAMES) for role in roles)
    assert orders == overlaps == prefixes == {10: 2, 50: 2, 90: 2}
    assert len(codes) == 24 and sorted(templates.values()) == [4, 4, 4]
    assert digest.hexdigest() == "435c05c41c68469371bc51381e87e205409716cb3d483c98aa1ac8f51e1585c4"


@pytest.mark.parametrize("depth,trial", [(0, 0), (50, -1), (90, 4)])
def test_binding_rejects_unregistered_cases(depth, trial):
    with pytest.raises(ValueError):
        binding_case(depth, trial)
