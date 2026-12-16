"""Content heads, source alignment and the isolated CPU seven-digit diagnostic."""
import itertools
import json
import random
import re
from types import SimpleNamespace

import pytest
import torch

from benchmarks import bench_mla_retrieval as bench
from scripts.llama3_to_viesi.distill import StageModel
from scripts.qwen3_to_viesi import distill_e2e as stage
from scripts.qwen3_to_viesi.needle_data import format_needle, mix_needles
from viesi import ViesiConfig, ViesiModel
from viesi.model import global_mla


class Grouped:
    """A BPE-like leading space fused to a group of digits, plus single bytes."""
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(piece) if len(piece) == 1 else 1000 + int(piece)
                for piece in re.findall(r" ?\d{1,3}|[\s\S]", text)]


@pytest.mark.parametrize("tok", [bench.Bytes(), Grouped()])
@pytest.mark.parametrize("kind", ["passkey", "mqar"])
def test_exact_record_positions_not_first_matching_digits(tok, kind):
    for seed in range(12):
        # Numerous repeated digits in the filler are deliberately ambiguous.
        filler = tok.encode("1234567" * 1024)[:2048]
        plain = format_needle(tok, filler, kind, random.Random(seed))
        ids, labels, weights, pairs = format_needle(tok, filler, kind, random.Random(seed), align=True)
        assert plain == (ids, labels, weights)
        assert pairs and sorted(pairs) == pairs
        for dst, src in pairs:
            assert src < weights.index(8.) <= dst < len(ids) - 1
            assert labels[src] == -100 and ids[src] == labels[dst] == ids[dst]
        if isinstance(tok, bench.Bytes):
            text = tok.decode(ids[:-1])
            # Check complete contiguous source runs, in requested order.
            for j in range(0, len(pairs), 7):
                dst, src = pairs[j]
                assert pairs[j:j + 7] == [(dst + n, src + n) for n in range(7)]
                assert text[src-1] == " " and text[src+7:src+9] == ".\n"
                assert text[src:src+7] == text[dst:dst+7]
            assert len(pairs) == sum(str.isdigit(c) for c in text[weights.index(8.):])


def test_plain_documents_padding_shard_replay_and_invalid_pairs():
    tok = bench.Bytes()
    row = [65] * 1024
    def batches(rank=0, world=1):
        return mix_needles(tok, itertools.repeat((row, row)), rank=rank, world=world, align=True)
    serial = list(itertools.islice(batches(), 20))
    assert list(itertools.islice(batches(1, 2), 10)) == serial[1::2]
    doc = next(item for item in serial if not item[3])
    needle = next(item for item in serial if item[3])
    pairs = next(stage.micro_batches([doc, needle], 2))[-1]
    assert pairs[0].eq(-1).all() and pairs[1].tolist() == [list(x) for x in needle[3]]
    assert next(stage.micro_batches([doc], 1))[-1].shape == (1, 1, 2)
    for bad in ((1, 1), (2, 3), (1024, 0), (9, -1), (5, 1)):
        with pytest.raises(ValueError, match="causal"):
            next(stage.micro_batches([(*doc[:3], [bad])], 1))


def test_varied_passkeys_only_supervise_answers_and_leave_other_tasks_unchanged():
    tok = bench.Bytes()
    row = [65] * 4096
    examples = [(row, row)] * 20
    ordinary = list(mix_needles(tok, examples, align=True))
    varied = list(mix_needles(tok, examples, align=True, varied_passkeys=True))
    changed = 0
    for default, current in zip(ordinary, varied, strict=True):
        if current == default:
            continue
        changed += 1
        ids, labels, weights, pairs = current
        assert len(ids) == 4096 and len(pairs) == 7
        assert labels[:-9] == [-100] * (4096 - 9) and labels[-9:] == ids[-9:]
        assert weights == [0.] * (4096 - 9) + [8.] * 9
        assert ids[-9] == ord(" ") and ids[-1] == tok.eos_token_id
        assert [dst for dst, _ in pairs] == list(range(4096 - 8, 4096 - 1))
        assert [ids[src] for _, src in pairs] == ids[-8:-1]
    assert changed == 5


def test_ambiguous_tokenization_rejects_alignment_without_changing_default():
    class Merged:
        eos_token_id = 1

        def encode(self, text, add_special_tokens=False):
            return [len(text)] if text else []

    args = Merged(), [2] * 128, "passkey"
    assert len(format_needle(*args, random.Random(11))) == 3
    with pytest.raises(ValueError, match="cannot isolate"):
        format_needle(*args, random.Random(11), align=True)


def test_sparse_alignment_matches_dense_source_nll_and_gradients():
    torch.manual_seed(75)
    q, k = (torch.randn(2, 2, 17, 6, requires_grad=True) for _ in range(2))
    pairs = torch.tensor([[[8, 3], [16, 5]], [[14, 0], [-1, -1]]])
    actual = global_mla.retrieval_loss(q, k, pairs)
    full = (q @ k.transpose(-1, -2) / 6**.5).masked_fill(
        torch.ones(17, 17, dtype=torch.bool).triu(1), -torch.inf).log_softmax(-1)
    expected = -(full[0, :, 7, 3] + full[0, :, 15, 5] + full[1, :, 13, 0]).mean()
    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(actual, (q, k))
    torch.testing.assert_close(grads, torch.autograd.grad(expected, (q, k)))
    assert not grads[0][:, :, -1].count_nonzero() and not grads[1][:, :, -1].count_nonzero()
    empty = global_mla.retrieval_loss(q, k, torch.full_like(pairs, -1))
    assert empty.item() == 0 and not any(g.count_nonzero() for g in torch.autograd.grad(empty, (q, k)))


@pytest.mark.parametrize("checkpoint", [False, True])
def test_alignment_only_changes_loss_and_reaches_q_k_not_v(monkeypatch, checkpoint):
    monkeypatch.setattr(global_mla, "_QUERY_TILE", 11)
    student = StageModel(bench.build("focused", 5), checkpoint_layers=checkpoint)
    ids, labels, pairs = bench.examples(random.Random(10), batch=2)
    hidden, loss, _ = student(ids, retrieval=pairs)
    plain = student(ids)[0]
    torch.testing.assert_close(hidden, plain, rtol=0, atol=0)
    mla = student.core.layers[1]["hybrid"].core
    loss.backward()
    assert mla.q_kv.weight.grad[:mla.head_dim].count_nonzero()
    assert mla.q_kv.weight.grad[mla.hidden_size:].count_nonzero()
    assert mla.k_up.weight.grad[:mla.head_dim].count_nonzero()
    assert not mla.k_up.weight.grad[mla.head_dim:].count_nonzero()
    assert mla.v_up.weight.grad is None or not mla.v_up.weight.grad.count_nonzero()
    assert student.core.token_embedding.weight.grad.count_nonzero()
    with pytest.raises(ValueError, match="uncached"):
        mla(hidden, use_cache=True, retrieval=pairs)


@pytest.mark.parametrize("rope", [False, True])
@torch.inference_mode()
def test_content_head_offsets_paging_and_decode(monkeypatch, rope):
    monkeypatch.setattr(global_mla.GlobalLatentCache, "page_size", 7)
    monkeypatch.setattr(global_mla, "_FLASH_TILE", 13)
    net = bench.build("focused", 13).eval()
    net.configure_long_context(long_context_rope=rope)
    layer = net.layers[1]["hybrid"].core
    raw = torch.randn(1, 33, 48)
    normal = layer.q_norm(layer._shape(raw, 1, 33))
    q = layer.rotate(layer._query(raw, 1, 33), 4095)
    torch.testing.assert_close(q[:, 0], normal[:, 0] * 1.5)
    torch.testing.assert_close(q[:, 1:], layer.rotary(normal[:, 1:], 4095) if rope else normal[:, 1:])
    ids = torch.randint(0, 257, (1, 71))
    expected = net(ids).logits
    changed = ids.clone()
    changed[:, 32:] = 19
    torch.testing.assert_close(net(changed).logits[:, :32], expected[:, :32])
    first = net.prefill(ids[:, :33], chunk_size=9)
    resumed = net.prefill(ids[:, 33:-1], cache=first.cache, chunk_size=8)
    last = net.decode_one_token(ids[:, -1:], resumed.cache)
    for actual, pos in [(first, 32), (resumed, 69), (last, 70)]:
        torch.testing.assert_close(actual.logits[:, -1], expected[:, pos], atol=2e-5, rtol=2e-5)
    assert last.cache.hybrid[1].length == 71


def test_legacy_config_parity_and_stage_inheritance(tmp_path):
    legacy = bench.build("baseline", 17).eval()
    data = legacy.config.to_dict()
    for key in ("global_retrieval_heads", "global_retrieval_scale"):
        del data["model"][key]
    restored = ViesiModel(ViesiConfig.from_dict(data)).eval()
    restored.load_state_dict(legacy.state_dict(), strict=True)
    ids = torch.arange(22)[None]
    torch.testing.assert_close(restored(ids).logits, legacy(ids).logits, rtol=0, atol=0)
    restored.configure_long_context(global_retrieval_heads=1, global_retrieval_scale=1.5)
    restored.load_state_dict(legacy.state_dict(), strict=True)
    assert restored.config == ViesiConfig.from_dict(restored.config.to_dict())
    (tmp_path / "viesi_config.json").write_text(json.dumps(restored.config.to_dict()))
    args = SimpleNamespace(dcp=tmp_path / "step_00000004", checkpoint=tmp_path / "transplant")
    assert stage.retrieval_options(args) == {"global_retrieval_heads": 1, "global_retrieval_scale": 1.5}
    for heads, scale in [(3, 1.), (-1, 1.), (True, 1.), (0, 2.), (1, float("nan")), (1, 0.)]:
        with pytest.raises(ValueError, match="global_retrieval"):
            restored.configure_long_context(global_retrieval_heads=heads, global_retrieval_scale=scale)


def test_benchmark_computes_exact_from_free_decode_without_issuing_gate(monkeypatch):
    # A constant answer must fail every cell, including the changed-value control.
    def constant(model, ids, timings=None):
        assert len(ids) == 4096
        if timings is not None:
            timings["prefill"].append(1.)
            timings["cache_bytes"] = 0
        return list(b"0000000")
    monkeypatch.setattr(bench, "greedy", constant)
    result = bench.evaluate(None, set())
    assert result["exact_total"] == dict(inline=0, changed=0, both=0, holdout=0)
    assert "checkpoint" not in result and "probe" not in result


def test_paired_challenge_changes_only_the_query():
    for depth, trial, _ in bench.scenarios():
        prompts, (a, again, b) = bench.challenge_case(depth, trial)
        assert a == again != b and all(len(ids) == 4096 for ids in prompts)
        single, first, second = map(bytes, prompts)
        assert single.count(a.encode()) == 1 and b.encode() not in single
        assert first.count(a.encode()) == first.count(b.encode()) == 1
        assert first.replace(b"amber receipt", b"ivory receipt") == second
