"""Structural checks for the frozen four-record length sweep, without a model."""
from hashlib import sha256
from itertools import combinations, product
import re

import pytest

from benchmarks.mla_four_records import LENGTHS, TRIALS, _WORDS, four_record_case


@pytest.mark.parametrize("length,trial", tuple(product(LENGTHS, range(TRIALS))))
def test_only_the_queried_word_changes(length, trial):
    names = _WORDS[trial]
    prompts, targets = four_record_case(length, trial)
    assert len(prompts) == len(targets) == len(set(targets)) == 4
    assert all(re.fullmatch("[1-9][0-9]{6}", value) for value in targets)
    controls = set()
    for ids, name, value in zip(prompts, names, targets, strict=True):
        assert isinstance(ids, list) and len(ids) == length
        text = bytes(ids).decode("ascii")
        assert text.endswith(": ") and not re.search(r"  | \n|\n[ \n]", text)
        assert sorted(re.findall(r"\d+", text)) == sorted(targets)
        assert all(text.count(word) == 1 + (word == name) for word in names)
        record_end = text.index(name) + len(name)
        number = text.index(value)
        assert 3 <= number - record_end <= 18 and text[number - 1] == " "
        assert "\n" not in text[record_end:number]
        query = text.rindex(name)
        assert 7 <= length - query - len(name) <= 22
        controls.add(text[:query] + "{}" + text[query + len(name):])
    assert len(controls) == 1


def test_matched_length_sweep_and_fingerprint():
    assert LENGTHS == (4096, 8192, 16384, 32768) and TRIALS == len(_WORDS) == 12
    assert len({w for group in _WORDS for w in group}) == 48
    for group in _WORDS:
        assert len(set(map(len, group))) == 1
        assert all(re.fullmatch("[a-z]{5,8}", w) for w in group)
        assert all(set(x).isdisjoint(y) for x, y in combinations(group, 2))

    digest = sha256()
    reference = {}
    orders, questions, values = set(), set(), set()
    shared = 0
    for length, trial in product(LENGTHS, range(TRIALS)):
        prompts, targets = four_record_case(length, trial)
        for ids, target in zip(prompts, targets, strict=True):
            digest.update(bytes(ids))
            digest.update(target.encode("ascii"))
        text = bytes(prompts[0]).decode("ascii")
        names = _WORDS[trial]
        order = tuple(sorted(range(4), key=lambda i: text.index(names[i])))
        starts = [text.rfind("\n", 0, text.index(names[i])) + 1 for i in order]
        question = "\n".join(text.splitlines()[-2:])
        near_distance = length - len(question) - starts[-1]
        assert 180 <= near_distance <= 380
        depth_pct = tuple(round(100 * start / length) for start in starts[:3])
        for pct, low, high in zip(depth_pct, (4, 24, 57), (12, 41, 76), strict=True):
            assert low <= pct <= high
        # Compare the complete record lines and query, not just the values.
        records = tuple(line for line in text.splitlines() if re.search(r"\d", line))
        assert len(records) == 4
        design = (records, question, targets, order, depth_pct, near_distance)
        assert reference.setdefault(trial, design) == design
        if length == LENGTHS[0]:
            orders.add(order)
            questions.add(question.replace(names[0], "{}"))
            values.update(targets)
            shared += len({value[:3] for value in targets}) < 4
    assert len(orders) > 1 and len(questions) == 6
    assert len(values) == 48 and shared == 6
    assert digest.hexdigest() == "d8ce1be29a77904e905b5c60e9b16e44fcb21fb4b399a639ca2e81f2aa7401a9"


@pytest.mark.parametrize("length,trial", [(512, 0), (4096, -1), (16384, 12)])
def test_out_of_protocol_inputs(length, trial):
    with pytest.raises(ValueError):
        four_record_case(length, trial)
