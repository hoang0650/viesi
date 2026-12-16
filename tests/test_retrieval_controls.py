"""Sanity checks on the matched synthetic CPU comparison, independent of learning."""
import pytest
import torch

from benchmarks.bench_retrieval_controls import VARIANTS, build, examples


@pytest.mark.parametrize("variant", VARIANTS)
@torch.inference_mode()
def test_matched_sizes_and_cache(variant, monkeypatch):
    monkeypatch.setenv("VIESI_SSM_BACKEND", "pytorch")
    torch.manual_seed(11)
    model = build(variant).eval()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 24840
    ids = torch.randint(32, (2, 33))
    expected = model(ids).logits
    out = model.prefill(ids[:, :-1], chunk_size=7)
    torch.testing.assert_close(out.logits, expected[:, -2:-1], atol=2e-5, rtol=2e-5)
    last = model.decode_one_token(ids[:, -1:], out.cache)
    torch.testing.assert_close(last.logits, expected[:, -1:], atol=2e-5, rtol=2e-5)


def test_swaps_and_new_queries_distinguish_slot_copying():
    ids, target, swapped, requery, other = examples(torch.Generator().manual_seed(5), 16, 48)
    assert (target != other).all()
    assert ((ids != swapped).sum(-1) == 2).all()
    assert torch.equal(ids[:, :-1], requery[:, :-1])
    for batch, answer in ((ids, target), (swapped, other), (requery, other)):
        for row, expected in zip(batch, answer):
            position, = (row[:-1] == row[-1]).nonzero().flatten()
            assert row[position + 1] == expected
