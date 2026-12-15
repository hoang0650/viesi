"""Unit checks around dataset construction and metric boundaries."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

_BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_BENCH))
from bench_niah_v038 import (  # noqa: E402
    KEY_LEN, KEY_MARKER, QUERY_MARKER, score_text, stable_seed, synthetic_case,
)


@pytest.mark.parametrize("depth", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_needle_positions_and_no_answer_in_query(depth):
    g = torch.Generator().manual_seed(84)
    prompt, answer, pos = synthetic_case(1024, depth, 4096, g)
    assert len(prompt) == 1024 and len(answer) == KEY_LEN
    assert pos == round(depth * (1024 - KEY_LEN - 2))
    assert prompt[pos] == KEY_MARKER and prompt[-1] == QUERY_MARKER
    assert torch.equal(prompt[pos + 1:pos + 1 + KEY_LEN], answer)
    assert (prompt == KEY_MARKER).sum() == (prompt == QUERY_MARKER).sum() == 1


def test_seed_namespaces_and_text_exact_vs_substring():
    assert stable_seed(38, "holdout", 2048, .25, 0) == stable_seed(38, "holdout", 2048, .25, 0)
    assert stable_seed(38, "holdout", 1) != stable_seed(38, "train", 1)
    assert score_text("1234567", "1234567.") == (True, True)
    assert score_text("1234567", "The answer: 1234567.") == (False, True)
    assert score_text("1234567", "912345678") == (False, False)
