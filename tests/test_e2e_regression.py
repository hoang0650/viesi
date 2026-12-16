"""CPU checks for sparse KL+CE head work and strict AdamW restore."""
from datetime import timedelta
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn.functional as F


def _sparse_head_worker(rank, root):
    import conftest  # noqa: F401  # Set up the checkout in each spawned process.
    from scripts.llama3_to_viesi import distill
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(Path(root) / "sparse").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(71)
        dense = torch.nn.Linear(8, 16, bias=False)
        head = distill.DistillationHead(8, 16, bias=False)
        head.load_state_dict(dense.state_dict())
        head = fully_shard(head, mesh=init_device_mesh("cpu", (2,)))
        teacher = torch.nn.Module()
        teacher.lm_head = torch.nn.Linear(8, 16, bias=False).requires_grad_(False)
        calls = []
        teacher.lm_head.register_forward_pre_hook(lambda mod, args: calls.append(args[0].shape[1]))
        hidden, refs = torch.randn(2, 12, 8), torch.randn(2, 12, 8)
        weights = torch.ones(2, 12)
        weights[:, -2:] = 8
        for valid_on_first in (0, 2):
            # One rank has zero or two labels, the other needs four full/partial tiles.
            labels = torch.arange(12).repeat(2, 1)
            labels[0, :12 - valid_on_first] = -100
            student = hidden.clone().requires_grad_()
            scores = dense(student[:, :-1])
            kl = F.kl_div((scores / 1.5).log_softmax(-1),
                          (teacher.lm_head(refs[:, :-1]) / 1.5).softmax(-1), reduction="none").sum(-1)
            ce = F.cross_entropy(scores.transpose(1, 2), labels[:, 1:], reduction="none")
            w = weights[:, 1:] * (labels[:, 1:] != -100)
            w = w / w.sum(1, keepdim=True).clamp_min(1)
            expected = ((.4 * ce + .6 * kl) * w).sum() / (1 + int(valid_on_first > 0))
            dense.zero_grad(set_to_none=True)
            expected.backward()
            local = hidden[rank:rank + 1].clone().requires_grad_()
            head.zero_grad(set_to_none=True)
            calls.clear()
            actual = head(local, labels[rank:rank + 1], teacher=teacher,
                          teacher_hidden=refs[rank:rank + 1], token_weights=weights[rank:rank + 1],
                          sparse=True, alpha=.4, temperature=1.5, scale_kl=False, chunk=3)
            forward_calls = list(calls)
            actual.backward()
            mean = actual.detach().clone()
            dist.all_reduce(mean)
            torch.testing.assert_close(mean / 2, expected)
            torch.testing.assert_close(head.weight.grad.full_tensor(), dense.weight.grad)
            torch.testing.assert_close(local.grad / 2, student.grad[rank:rank + 1])
            # Finish all collectives before checking the rank-specific work.
            assert forward_calls == ([max(1, valid_on_first)] if rank == 0 else [3, 3, 3, 2])
            if rank == 0:
                assert calls == forward_calls  # No backward recomputation for a single tile.
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_sparse_fsdp_matches_dense_without_padding_to_peer_tile_count(tmp_path):
    mp.spawn(_sparse_head_worker, args=(tmp_path.resolve(),), nprocs=2)


@pytest.mark.parametrize("change", ["dtype", "shape"])
def test_resume_rejects_cast_or_truncation_of_adam_moments(tmp_path, change):
    from scripts.llama3_to_viesi import training_checkpoint as checkpoints
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    state, optim = checkpoints.get_state_dict(model, optimizer, options=checkpoints.OPTIONS)
    moments = optim["state"]["weight"]
    original = moments["exp_avg"]
    moments["exp_avg"] = original.double() if change == "dtype" else torch.cat((original, original))
    dcp.save({"model": state, "optim": optim}, checkpoint_id=tmp_path / "step_00000001")
    marker = {"version": 2, "signature": "same", "progress": {"step": 1},
              "trainable": checkpoints._trainable(model), "param_groups": checkpoints._groups(optim),
              "active_optimizer": sorted(optim["state"])}
    (tmp_path / "resume.json").write_text(json.dumps(marker), encoding="utf-8")
    restored = torch.nn.Linear(4, 3)
    with pytest.raises(ValueError, match="AdamW shape/dtype.*weight.*exp_avg"):
        checkpoints.load_training(restored, torch.optim.AdamW(restored.parameters()), tmp_path, "same")


def test_ce_only_stage_skips_teacher_and_matches_dense(monkeypatch):
    from scripts.llama3_to_viesi import distill
    from scripts.qwen3_to_viesi import distill_e2e as e2e

    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = torch.nn.Module()
            self.core.lm_head = torch.nn.Linear(4, 7)
            self.embedding = torch.nn.Embedding(7, 4)

        def forward(self, ids, refs=None):
            return self.embedding(ids), None, None

        def logits(self, hidden):
            return self.core.lm_head(hidden)

    monkeypatch.setattr(distill, "teacher_body", lambda *a: pytest.fail("CE-only evaluated teacher"))
    student = Student()
    ids = torch.tensor([[2, 1, 3, 4, 5]])
    loss = e2e.e2e_loss(student, None, ids, ids, alpha=0., temperature=1.5, chunk=2)
    expected = F.cross_entropy(student.logits(student(ids)[0])[0, :-1], ids[0, 1:])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert student.core.lm_head.weight.grad.count_nonzero()


def test_kl_only_skips_ce(monkeypatch):
    from scripts.llama3_to_viesi import distill

    monkeypatch.setattr(F, "cross_entropy", lambda *a, **kw: pytest.fail("KL-only evaluated CE"))
    scores = torch.randn(2, 4, 8, requires_grad=True)
    teacher = torch.nn.Module()
    teacher.lm_head = torch.nn.Identity()
    ref = torch.randn_like(scores)
    loss = distill._tiled_loss(lambda h: h, scores, torch.zeros(2, 4, dtype=torch.long),
                               teacher=teacher, teacher_hidden=ref, alpha=0., scale_kl=False, chunk=2)
    expected = F.kl_div((scores[:, :-1] / 2).log_softmax(-1), (ref[:, :-1] / 2).softmax(-1),
                        reduction="sum") / 6
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert scores.grad.count_nonzero()


@pytest.mark.parametrize("alpha", [0., .5])
def test_stage2_cli_weighted_resume_matches_continuous_and_checks_cursor(tmp_path, monkeypatch, alpha):
    import itertools
    from types import SimpleNamespace

    import numpy as np
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    from transformers import AutoTokenizer

    from scripts.llama3_to_viesi import distill
    from scripts.llama3_to_viesi.common import save_core
    from scripts.qwen3_to_viesi import distill_e2e as e2e
    from test_distill_e2e import teacher, tiny

    class Tokenizer:
        eos_token_id = 1

        def __len__(self):
            return 64

        def get_vocab(self):
            return {str(i): i for i in range(64)}

        def encode(self, text, add_special_tokens=False):
            # A compact encoding lets the complete MQAR example fit on CPU.
            return [2 + sum(map(ord, text[i:i + 12])) % 62 for i in range(0, len(text), 12)]

        def save_pretrained(self, path):
            (path / "tokenizer.json").write_text("{}")

    def load_teacher(args, device):
        assert args.alpha > 0, "CE-only loaded teacher weights"
        torch.manual_seed(51)
        model = teacher()
        model.config = SimpleNamespace(vocab_size=64)
        return model

    torch.set_num_threads(1)
    model = tiny()
    cfg, source = tmp_path / "config", tmp_path / "step_00019530"
    save_core(model, cfg)
    dcp.save({"model": distill.StageModel(model).state_dict()}, checkpoint_id=source)
    data = tmp_path / "corpus.bin"
    (2 + np.arange(8 * 96, dtype="<u4") % 62).tofile(data)
    counter = itertools.count()

    def setup():
        dist.init_process_group("gloo", init_method=(tmp_path / f"rdv{next(counter)}").as_uri(),
                                rank=0, world_size=1)
        return 0, 1, torch.device("cpu")

    def tiny_checkpoint(args):
        # Replace only the fixed 36-layer/4096-token input contract.
        assert args.seq_len == 4096
        args.seq_len = 96

    monkeypatch.setattr(distill, "setup", setup)
    monkeypatch.setattr(e2e, "validate_checkpoint", tiny_checkpoint)
    monkeypatch.setattr(e2e, "load_teacher", load_teacher)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    seen = []
    real_loss = e2e.e2e_loss

    def record(student, frozen, ids, labels, **kw):
        assert (frozen is None) == (alpha == 0)
        seen.append((ids.clone(), labels.clone(), kw["token_weights"].clone()))
        return real_loss(student, frozen, ids, labels, **kw)

    monkeypatch.setattr(e2e, "e2e_loss", record)

    def run(output, stop, *extra, coefficient=alpha):
        seen.clear()
        e2e.main(["--checkpoint", str(cfg), "--dcp", str(source), "--output", str(output),
                  "--data", str(data), "--micro-batch-size", "2", "--grad-accum", "2",
                  "--steps", "4", "--stop-after", str(stop), "--logit-chunk", "16",
                  "--warmup", "4", "--lr", ".001", "--alpha", str(coefficient),
                  "--no-compile-teacher", *extra])
        return list(seen)

    full, split = tmp_path / "full", tmp_path / "split"
    all_batches = run(full, 2)
    assert any(w.max() == 8 and w.min() == 0 for _, _, w in all_batches)
    first = run(split, 1)
    with pytest.raises(ValueError, match="Resume arguments"):
        # Changing the objective must fail even when the parameter groups match.
        run(split, 2, "--resume", coefficient=.75 if alpha else .5)
    manifest = split / "resume.json"
    saved = manifest.read_text(encoding="utf-8")
    changed = json.loads(saved)
    changed["progress"]["batches_consumed"] -= 1
    manifest.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="cursor"):
        run(split, 2, "--resume")
    manifest.write_text(saved, encoding="utf-8")
    last = run(split, 2, "--resume")
    torch.testing.assert_close(first + last, all_batches, rtol=0, atol=0)
    snapshots = []
    for directory in (full, split):
        file = directory / "cpu.pt"
        dcp_to_torch_save(directory / "step_00000002", file)
        snapshots.append(torch.load(file, map_location="cpu", weights_only=True))
    torch.testing.assert_close(snapshots[0]["model"], snapshots[1]["model"], rtol=0, atol=0)
    torch.testing.assert_close(snapshots[0]["optim"]["state"], snapshots[1]["optim"]["state"],
                               rtol=0, atol=0)
    assert snapshots[0]["optim"]["param_groups"] == snapshots[1]["optim"]["param_groups"]
