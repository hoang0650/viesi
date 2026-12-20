"""Native Qwen3 fixture invariants, independent of any model or prediction."""
from hashlib import sha256
import os
import re
from struct import pack

import pytest

from benchmarks.mla_subword_cases import load_tokenizer
from benchmarks.mla_subword_holdout import _WORDS, four_record_case


@pytest.fixture(scope="module")
def tokenizer():
    path = os.getenv("VIESI_QWEN_TOKENIZER")
    if not path:
        pytest.skip("Set VIESI_QWEN_TOKENIZER to the pinned local tokenizer.json")
    return load_tokenizer(path)


def test_frozen_qwen_holdout(tokenizer):
    digest, values = sha256(), set()
    assert len(_WORDS) == 12 and len({w for names in _WORDS for w in names}) == 48
    for trial, names in enumerate(_WORDS):
        varying = sum(len(set(col)) > 1 for col in zip(*names, strict=True))
        assert (varying == 1) == (trial >= 6)
        prompts, codes = four_record_case(tokenizer, trial)
        assert len(prompts) == len(codes) == 4
        assert all(re.fullmatch("[1-9][0-9]{6}", code) for code in codes)
        assert len({code[:2] for code in codes}) == (1 if trial % 2 else 4)
        values.update(codes)
        controls, positions = set(), []
        for ids, name, code in zip(prompts, names, codes, strict=True):
            text = tokenizer.decode(ids)
            encoded = tokenizer.encode(text, add_special_tokens=False)
            assert len(ids) == 4096 and ids == encoded.ids
            assert sorted(re.findall(r"\d+", text)) == sorted(codes)
            assert all(text.count(w) == 1 + (w == name) for w in names)
            line = text.rfind("\n", 0, text.index(name)) + 1
            positions.append(encoded.char_to_token(line))
            assert code in text[line:text.index("\n", line)]
            query = text.rindex(name)
            start = encoded.char_to_token(query)
            end = encoded.char_to_token(query + len(name) - 1) + 1
            assert end - start == (1 if trial % 6 < 4 else 2)
            assert tokenizer.decode(ids[start:end]) == " " + name
            controls.add((tuple(ids[:start]), tuple(ids[end:])))
            digest.update(pack("<4096I", *ids))
            digest.update(code.encode("ascii"))
        assert len(controls) == 1
        bands = ((200, 625), (975, 1540), (1880, 2750), (3290, 3840))
        assert all(lo <= pos <= hi for pos, (lo, hi) in zip(sorted(positions), bands, strict=True))
    assert len(values) == 48
    assert digest.hexdigest() == "819f4507e92568a632720cad749e7f7cc3c5ce41097b33bf8cd1de777d5a9ba9"


@pytest.mark.parametrize("trial", [-1, 12])
def test_qwen_holdout_rejects_unknown_trial(tokenizer, trial):
    with pytest.raises(ValueError):
        four_record_case(tokenizer, trial)
