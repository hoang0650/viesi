"""Compare the single-query CPU shortcut with the dense multi-query implementation."""
import pytest
import torch

from viesi.model.ngram_memory import NGramContext, NGramMemory


@pytest.mark.parametrize("window", [1, 2, 7, 36, 64])
def test_intersections_match_dense_for_every_threshold(window):
    # One row has exactly one key supported by all W links. Other rows
    # exercise touching, separated, missing and out-of-order spans.
    i = torch.arange(window)
    starts = torch.stack((i.flip(0) + 1, i * window + 1,
                          torch.where(i % 3 == 0, -1, 2 * i + 2), torch.full_like(i, -1)))
    length = 4 * window + 9
    ids = torch.arange(length).remainder(2).expand(4, -1)
    recent = starts[:, None, :].expand(-1, 2, -1)
    for threshold in range(1, window + 1):
        opts = NGramMemory(gain=3.17, window=window, min_matches=threshold, continuation_gain=3.71)
        dense = NGramContext(opts, ids, recent, 2).bias(length - 2, 2, 0, length)[:, :, -1:]
        decode = NGramContext(opts, ids, recent[:, -1:], 1)
        for lo, hi in [(0, length), (0, 1), (1, 3), (window, window + 1),
                       (window + 1, 2 * window + 3), (length - 1, length)]:
            actual = decode.bias(length - 1, 1, lo, hi - lo)
            torch.testing.assert_close(actual, dense[..., lo:hi], atol=0, rtol=0)


@pytest.mark.parametrize("continuation", [0., 6.])
def test_actual_links_and_continuations_across_key_tiles(monkeypatch, continuation):
    opts = NGramMemory(order=1, window=5, continuation_gain=continuation)
    ids = torch.tensor([[1, 1, 2, 3, 1, 2, 3, 4, 4], [7, 8, 7, 8, 9, 9, 0, 0, 7]])
    ctx = opts.prepare(ids, None, ids.size(1))
    dense = ctx.bias(0, ids.size(1), 0, ids.size(1))
    calls = []
    original = ctx._interval_bias

    def record(*args):
        calls.append(args[1:])
        return original(*args)

    monkeypatch.setattr(ctx, "_interval_bias", record)
    for q in range(ids.size(1)):
        # The pair before key 2 lies entirely outside its tile.
        tiles = [ctx.bias(q, 1, lo, hi - lo) for lo, hi in [(0, 2), (2, 3), (3, 8), (8, 9)]]
        torch.testing.assert_close(torch.cat(tiles, -1), dense[:, :, q:q + 1], atol=0, rtol=0)
    assert (1, 2, 1) in calls
    assert dense[0, 0, 1, 2] == opts.gain + continuation


@pytest.mark.parametrize("batch,window", [(5, 4), (1, 65)])
def test_large_batches_and_windows_keep_dense_fallback(monkeypatch, batch, window):
    ids = torch.tensor([[1, 2, 1, 2, 3]]).expand(batch, -1)
    ctx = NGramMemory(order=2, window=window).prepare(ids, None, ids.size(1))
    monkeypatch.setattr(ctx, "_interval_bias", lambda *a: pytest.fail("expected tensor fallback"))
    torch.testing.assert_close(ctx.bias(4, 1, 0, 5), ctx.bias(0, 5, 0, 5)[:, :, -1:], atol=0, rtol=0)
