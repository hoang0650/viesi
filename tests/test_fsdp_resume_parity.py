"""Exercise the real train/save/resume loop with a four-layer VIESI student."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.llama3_to_viesi import distill
from scripts.llama3_to_viesi.common import make_config, save_core
from scripts.llama3_to_viesi.data import packed_batches
from scripts.llama3_to_viesi.training_checkpoint import export_model
from scripts.llama3_to_viesi.transplant import transplant


class TinyTokenizer:
    eos_token_id = 1

    def __len__(self):
        return 64

    def encode(self, text, add_special_tokens=False):
        return [int(token) for token in text.split()]


def _teacher(device):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(13)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        tie_word_embeddings=False,
    )).eval().requires_grad_(False)
    return model.to(device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)


def _logs(captured, step):
    rows = [json.loads(line) for line in captured.splitlines() if line.startswith("{")]
    return next(row for row in rows if row.get("step") == step)


@pytest.mark.parametrize("device_type", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or os.name == "nt", reason="CUDA FSDP requires Linux/NCCL")),
])
@pytest.mark.parametrize("stage,lora", [("layerwise", 0), ("end2end", 0), ("end2end", 4)])
def test_fsdp_resume_parity(stage, lora, device_type, tmp_path, monkeypatch, capsys):
    assert_fsdp_resume_parity(stage, lora, device_type, tmp_path, monkeypatch, capsys)


def assert_fsdp_resume_parity(stage, lora, device_type, tmp_path, monkeypatch, capsys,
                              teacher_factory=_teacher):
    from transformers import AutoTokenizer
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: TinyTokenizer())
    torch.set_num_threads(1)
    # Optional externally launched multi-rank check; use a shared directory
    # on the same host, unique to this test invocation.
    world = int(os.getenv("VIESI_TEST_FSDP_WORLD", "1"))
    rank = int(os.getenv("VIESI_TEST_FSDP_RANK", "0"))
    if world > 1:
        tmp_path = Path(os.environ["VIESI_TEST_FSDP_ROOT"]).resolve() / f"{stage}-{lora}-{device_type}"
    cpu = torch.device("cpu")
    device = torch.device("cuda", rank) if device_type == "cuda" else cpu
    checkpoint = tmp_path / "initial"
    data = tmp_path / "corpus.jsonl"
    ready = tmp_path / "fixture_ready"
    if rank == 0:
        tmp_path.mkdir(parents=True, exist_ok=True)
        teacher = teacher_factory(cpu)
        cfg = make_config(64, 32, 4, 64, 4, 16, 2, (3,))
        cfg.attention_qk_norm = teacher.config.model_type == "qwen3"
        cfg.rms_norm_eps = teacher.config.rms_norm_eps
        save_core(transplant(teacher, cfg, torch.float32)[0], checkpoint)
        del teacher
        data.write_text("\n".join(json.dumps({"text": " ".join(
            str(2 + (i * 11 + j * 7) % 62) for j in range(3 + i % 13))})
            for i in range(80)), encoding="utf-8")
        ready.touch()
    else:
        deadline = time.monotonic() + 60
        while not ready.exists():
            if time.monotonic() >= deadline:
                pytest.fail("Rank 0 never published fixture")
            time.sleep(.1)
    counter = iter(range(4))

    def setup():
        path = (tmp_path / f"rendezvous_{next(counter)}").as_uri()
        if device_type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device_type == "cuda" else "gloo",
                                init_method=path, rank=rank, world_size=world)
        return rank, world, device

    monkeypatch.setattr(distill, "setup", setup)

    def run(out, stop, resume=False, sync_every=False):
        opts = argparse.Namespace(
            checkpoint=checkpoint, data=data, hf_data=None, data_revision=None,
            data_config=None, data_split="train", output=tmp_path / out,
            seq_len=16, grad_accum=2, sync_every_microstep=sync_every,
            logit_chunk=8, steps=5, tokens=None, resume=resume, stop_after=stop,
            checkpoint_only=True, checkpoint_every=0, seed=123, lr=1e-3, warmup=1,
            no_activation_checkpointing=False, cpu_offload=False,
            wandb_project=None, peak_tflops_per_gpu=None,
        )

        def loss_factory(model, teacher, tok, target):
            def loss(batch):
                ids, labels = (torch.tensor([x], device=target) for x in batch)
                return distill.distillation_loss(model, teacher, ids, labels, stage, chunk=8)
            return loss

        distill.train(opts, stage, lambda tok, rank, world: packed_batches(opts, tok, rank, world),
                      loss_factory, teacher_factory=teacher_factory, lora_rank=lora)
        return capsys.readouterr().out

    continuous = run("full", 4)
    run("restart", 2)
    assert not dist.is_initialized()
    resumed = run("restart", 4, resume=True)
    if world > 1:
        run("sync", 4, sync_every=True)
    if rank != 0:
        return
    dirs = [tmp_path / kind / "step_00000004" for kind in ("full", "restart")]
    a, b = map(export_model, dirs)
    assert a.keys() == b.keys()
    if lora:
        assert any(k.endswith(".b.weight") and torch.count_nonzero(v) for k, v in a.items())
    assert any(".hybrid.core." in k for k in a)
    atol = 0 if device_type == "cpu" else 1e-2
    for name in a:
        torch.testing.assert_close(a[name], b[name], atol=atol, rtol=0, msg=name)
    assert _logs(continuous, 4)["loss"] == pytest.approx(_logs(resumed, 4)["loss"], abs=atol)
    for source in dirs:
        dcp_to_torch_save(source, source.parent / "tiny_state.pt")
    opt_a, opt_b = (torch.load(d.parent / "tiny_state.pt", weights_only=False)["optim"] for d in dirs)
    assert opt_a["param_groups"] == opt_b["param_groups"]
    assert opt_a["state"].keys() == opt_b["state"].keys()
    for name, entry in opt_a["state"].items():
        for slot, value in entry.items():
            torch.testing.assert_close(value, opt_b["state"][name][slot], atol=atol, rtol=0)
    marker_path = tmp_path / "restart" / "resume.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["progress"]["batches_consumed"] == 8
    assert marker["progress"]["scheduler"]["horizon"] == 5
    # A missing trainable cannot be silently skipped by the load planner.
    if world > 1:
        synced = export_model(tmp_path / "sync" / "step_00000004")
        for name in a:
            # Reduction order differs when each microstep communicates.
            torch.testing.assert_close(a[name], synced[name],
                                       atol=1e-4 if device_type == "cpu" else 1e-2,
                                       rtol=0, msg=name)
        return
    marker["trainable"].pop()
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(ValueError, match="Trainable keys"):
        run("restart", 5, resume=True)


@pytest.mark.parametrize("layers", [True, False])
def test_compiled_teacher_matches_eager(layers):
    torch.set_num_threads(1)
    teacher = _teacher(torch.device("cpu"))
    ids = torch.arange(16)[None]
    eager = distill.teacher_body(teacher, ids, layers)
    compiled = distill.compile_teacher_body(teacher, layers, backend="eager", fullgraph=True)
    for batch in (ids, ids + 1):
        if batch is not ids:
            eager = distill.teacher_body(teacher, batch, layers)
        last, refs = compiled(batch)
        torch.testing.assert_close(last, eager[0])
        assert len(refs) == len(eager[1])
        for actual, expected in zip(refs, eager[1]):
            torch.testing.assert_close(actual, expected)


def test_packs_across_document_boundaries(tmp_path):
    data = tmp_path / "corpus.jsonl"
    data.write_text('{"text":"3 4"}\n{"text":"5 6"}\n{"text":"7 8 9 10"}\n', encoding="utf-8")
    args = argparse.Namespace(data=data, seq_len=5, hf_data=None, data_revision=None,
                              data_config=None, data_split="train")
    streams = [list(packed_batches(args, TinyTokenizer(), rank, 2)) for rank in range(2)]
    assert streams == [[([3, 4, 1, 5, 6], [3, 4, 1, 5, 6])],
                       [([1, 7, 8, 9, 10], [1, 7, 8, 9, 10])]]



@pytest.mark.parametrize("corruption", ["missing_model", "extra_model", "missing_moment"])
def test_rejects_corrupt_dcp_keyset(tmp_path, corruption):
    import torch.distributed.checkpoint as dcp
    from scripts.llama3_to_viesi.training_checkpoint import _metadata

    name = "core.layers.0.mlp.w1.a.weight"
    weights = {} if corruption == "missing_model" else {name: torch.zeros(2, 2)}
    if corruption == "extra_model":
        weights["unexpected.trainable"] = torch.zeros(1)
    optim = {name: {"step": torch.tensor(2.), "exp_avg": torch.zeros(2, 2),
                    "exp_avg_sq": torch.zeros(2, 2)}}
    if corruption == "missing_moment":
        del optim[name]["exp_avg_sq"]
    path = tmp_path / "corrupt"
    dcp.save({"model": weights, "optim": {"state": optim}}, checkpoint_id=path)
    error = "AdamW moments" if corruption == "missing_moment" else "Model state keys"
    with pytest.raises(ValueError, match=error):
        _metadata(path, [name], [name])
