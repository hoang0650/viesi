"""Stage transfer, recurrence horizons, loss semantics and curriculum replay on CPU."""
from functools import partial
import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F

from scripts.llama3_to_viesi import distill
from scripts.llama3_to_viesi.common import make_config, read_config, save_core
from scripts.llama3_to_viesi.training_checkpoint import export_model
from scripts.qwen3_to_viesi import distill_e2e as e2e
from scripts.qwen3_to_viesi import extend_context_1m as extension
from viesi import ViesiModel, ensure_long_horizon_ssm_heads_
from viesi.model.mamba2_block import Mamba2Block, bias_half_lives, pytorch_ssd_step


def tiny():
    torch.manual_seed(531)
    config = make_config(64, 32, 4, 64, 4, 16, 2, (3,), qk_norm=True)
    config.sliding_window = 5
    return ViesiModel(config)


def test_decay_follows_ssd_recurrence_and_adamw_groups():
    model = Mamba2Block(64, d_state=4, headdim=8, expand=1)
    orig = {k: v.clone() for k, v in model.named_parameters()}
    ensure_long_horizon_ssm_heads_(model)
    changed = model.A_log != orig["A_log"]
    assert changed.sum() == 2 and torch.equal(changed, model.dt_bias != orig["dt_bias"])
    assert torch.equal(model.D, orig["D"])
    half = bias_half_lives(model.A_log, model.dt_bias)
    torch.testing.assert_close(half[changed].sort().values, torch.tensor([1e5, 1e6]), rtol=2e-6, atol=0)
    # With no input, the *actual* step must decay a unit state by 2^(-1/h).
    _, state = pytorch_ssd_step(torch.zeros(1, 8, 8), torch.zeros(1, 8), model.A_log,
                                torch.zeros(1, 4), torch.zeros(1, 4), model.D, torch.ones(1, 8, 8, 4),
                                dt_bias=model.dt_bias, dt_softplus=True)
    torch.testing.assert_close(state[0, :, 0, 0], torch.exp2(-1 / half), rtol=0, atol=1e-7)
    decay = {id(v): g["weight_decay"] for g in distill.optimizer_groups(model) for v in g["params"]}
    assert all(decay[id(v)] == 0 for v in (model.A_log, model.dt_bias, model.D))
    assert decay[id(model.in_proj.weight)] > 0


class Body(torch.nn.Embedding):
    def forward(self, input_ids, use_cache):
        assert not use_cache
        return SimpleNamespace(last_hidden_state=super().forward(input_ids))


def teacher():
    t = torch.nn.Module()
    t.model = Body(64, 32)
    t.lm_head = torch.nn.Linear(32, 64, bias=False)
    return t.requires_grad_(False).eval()


def test_kl_ce_matches_dense_teacher_to_student_and_updates_all_layers():
    student = distill.StageModel(tiny())
    t = teacher()
    ids = torch.randint(64, (2, 13))
    labels = ids.clone()
    labels[:, :5] = -100
    a, tau = .73, 1.7
    loss = e2e.e2e_loss(student, t, ids, labels, alpha=a, temperature=tau, chunk=3)
    with torch.no_grad():
        valid = labels[:, 1:] != -100
        scores = student.logits(student(ids)[0])[:, :-1][valid]
        target = t.lm_head(t.model(ids, False).last_hidden_state)[:, :-1][valid]
        kl = F.kl_div((scores / tau).log_softmax(-1), (target / tau).softmax(-1), reduction="batchmean")
        expected = a * kl + (1 - a) * F.cross_entropy(scores, labels[:, 1:][valid])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(p.grad is None for p in t.parameters())
    for p in [student.core.lm_head.weight, student.core.token_embedding.weight,
              *(layer["hybrid"].core.norm.weight for layer in student.core.layers)]:
        assert torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)
    with pytest.raises(ValueError, match="temperature"):
        e2e.e2e_loss(student, t, ids, labels, alpha=a, temperature=2.1, chunk=3)


@pytest.mark.parametrize("differential", [False, True])
def test_stage_transfer_and_resume_across_length_change(tmp_path, monkeypatch, capsys, differential):
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    base = tiny()
    config, source = tmp_path / "cfg", tmp_path / "stage1"
    save_core(base, config)
    step = source / "step_00019530"
    dcp.save({"model": distill.StageModel(base).state_dict(), "optim": {"unrelated": torch.ones(2)}},
             checkpoint_id=step)
    (source / "resume.json").write_text(json.dumps({"version": 2, "progress": {"step": 19530}}))
    assert e2e.resolve_source(source, 19530) == step
    with pytest.raises(ValueError, match="19530"):
        e2e.resolve_source(step, 19531)

    class Tokenizer:
        def __len__(self):
            return 64

        def save_pretrained(self, path):
            (path / "tokenizer.json").write_text("{}")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    calls = iter(range(3))

    def setup():
        dist.init_process_group("gloo", init_method=(tmp_path / f"r{next(calls)}").as_uri(),
                                world_size=1, rank=0)
        return 0, 1, torch.device("cpu")

    monkeypatch.setattr(distill, "setup", setup)
    plan = extension.schedule([12, 20], [1, 2])
    length_at = partial(extension.length_at, plan)

    def stream(tok, rank, world):
        for i in range(1, 4):
            n = length_at(i)
            yield from e2e.micro_batches([([j] * n, [j] * n) for j in range(1, 5)], 2)

    def loss_factory(model, reference, tok, device):
        return lambda pair: extension.context_loss(model, *pair, sequence_parallel=True, chunk=5)

    def run(name, stop, resume=False):
        args = e2e.stage_parser("tiny").parse_args([
            "--checkpoint", str(config), "--dcp", str(step), "--output", str(tmp_path / name),
            "--steps", "3", "--stop-after", str(stop), "--grad-accum", "2", "--micro-batch-size", "2",
            "--lr", ".001", "--warmup", "3",
        ])
        args.slow_head_fraction = .25
        args.resume, args.sequence_parallel = resume, True
        distill.train(args, "extension", stream, loss_factory, student_factory=partial(e2e.make_student, args),
                      length_for_step=length_at,
                      optimizer_groups_factory=e2e.e2e_optimizer_groups if differential else None)
        return [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]

    logs = run("full", 3)
    assert [r["tokens"] for r in logs if "tokens" in r] == [48, 128, 208]
    assert [r["checkpoint_step"] for r in logs if "checkpoint_step" in r] == [1, 3]
    assert read_config(tmp_path / "full").long_context_rope
    run("pause", 1)
    resumed_logs = run("pause", 3, True)
    if differential:
        first = next(r for r in logs if r.get("step") == 1)
        assert first["group_lr"]["mla_retrieval"] == 3 * first["lr"]
        assert first["group_lr"]["backbone"] == first["group_lr"]["zero_decay"] == first["lr"]
        assert first["grad_norm_before_clip"] > 0
        manifest = json.loads((tmp_path / "pause" / "resume.json").read_text())
        assert len(manifest["param_groups"]) == 3
        assert next(r for r in resumed_logs if r.get("step") == 2)["group_lr"] == next(
            r for r in logs if r.get("step") == 2)["group_lr"]
    full, resumed = (export_model(tmp_path / name / "step_00000003") for name in ("full", "pause"))
    torch.testing.assert_close(full, resumed, rtol=0, atol=0)
    assert torch.equal(full["layers.0.hybrid.core.D"].round(), base.layers[0]["hybrid"].core.D)
    assert not torch.equal(full["lm_head.weight"], base.lm_head.weight)
    assert (full["lm_head.weight"] - base.lm_head.weight).abs().max() < .01


def test_schedule():
    plan = extension.schedule(extension.CONTEXTS, [2])
    assert [extension.length_at(plan, i) for i in (1, 3, 5, 7, 10)] == list(extension.CONTEXTS)
    with pytest.raises(ValueError):
        extension.schedule([8192, 4096], [2])
    with pytest.raises(ValueError):
        extension.schedule([8192, 32768], [1, 0])


def test_native_config_survives_hf_serialization(tmp_path):
    from viesi.export.hf_export import ViesiHFConfig
    model = tiny()
    model.configure_long_context(long_context_rope=True, global_kv_dtype="fp8", yarn_factor=16)
    ViesiHFConfig.from_viesi_config(model.config).save_pretrained(tmp_path)
    loaded = ViesiHFConfig.from_pretrained(tmp_path).to_viesi_config()
    assert loaded == model.config


@torch.inference_mode()
def test_prefill_cache_releases_ssd_chunk_workspace():
    model = tiny().eval()
    cache = model.prefill(torch.randint(64, (1, 79)), chunk_size=64).cache
    for index in (0, 2):
        conv, state = cache.hybrid[index]
        assert conv.untyped_storage().nbytes() == conv.nbytes
        assert state.untyped_storage().nbytes() == state.nbytes
    before = cache.hybrid[0][1].data_ptr()
    model.decode_one_token(torch.tensor([[3]]), cache)
    assert cache.hybrid[0][1].data_ptr() == before

@pytest.mark.parametrize("alpha", [0., .35, 1.])
def test_weighted_needle_ce_and_kl_amplify_answer_without_haystack_gradient(alpha):
    t = SimpleNamespace(lm_head=lambda x: x)
    # Positions 1 and 2 predict query and answer. A masked token at 1
    # leaves position 0 unsupervised; second example has a shorter answer span.
    h = torch.zeros(2, 5, 2, requires_grad=True)
    labels = torch.tensor([[-100, -100, 0, 0, -100], [-100, 0, -100, -100, -100]])
    w = torch.tensor([[0, 90, 1, 8, 90], [0, 8, 0, 0, 0]], dtype=torch.float32)
    refs = torch.zeros_like(h)
    refs[..., 0] = 2
    loss = distill._tiled_loss(lambda x: x, h, labels, teacher=t, teacher_hidden=refs,
                               token_weights=w, sparse=True, alpha=alpha, chunk=1)
    loss.backward()
    assert torch.isfinite(loss) and h.grad.isfinite().all()
    assert h.grad[0, 0].count_nonzero() == 0
    assert h.grad[0, 3:].count_nonzero() == 0 and h.grad[1, 1:].count_nonzero() == 0
    torch.testing.assert_close(h.grad[0, 2], 8 * h.grad[0, 1])
    torch.testing.assert_close(h.grad[0, 1] + h.grad[0, 2], h.grad[1, 0])


def test_weighted_empty_microbatch_is_differentiable_zero():
    h = torch.randn(2, 5, 2, requires_grad=True)
    labels = torch.full((2, 5), -100)
    loss = distill._tiled_loss(lambda x: x, h, labels, teacher=SimpleNamespace(lm_head=lambda x: x),
                               teacher_hidden=h.detach(), token_weights=torch.zeros_like(labels), sparse=True)
    loss.backward()
    assert loss == 0 and h.grad is not None and not h.grad.count_nonzero()


def test_stage2_optimizer_full_hybrid_groups():
    from viesi.model.mamba2_block import Mamba2Block
    learner = distill.StageModel(tiny())
    learner.core.layers[0]["hybrid"].core = Mamba2Block(32, d_state=4, headdim=8, expand=1)
    groups = e2e.e2e_optimizer_groups(learner, 2e-5)
    by_param = {id(p): g for g in groups for p in g["params"]}
    assert len(by_param) == sum(len(g["params"]) for g in groups)
    assert len(by_param) == sum(p.requires_grad for p in learner.parameters())
    for name, p in learner.named_parameters():
        group = by_param[id(p)]
        if "norm" in name or "embedding" in name or name.rsplit(".", 1)[-1] in {"A_log", "dt_bias", "D"}:
            assert group["weight_decay"] == 0 and group["lr"] == 2e-5
        elif ".hybrid.core." in name and any(f".{k}." in name for k in ("q_kv", "k_up", "v_up", "o_proj")):
            assert group["weight_decay"] == .01 and group["lr"] == 3 * 2e-5
        elif name.endswith("lm_head.weight"):
            assert group["weight_decay"] == .01 and group["lr"] == 2e-5
    assert [g["name"] for g in groups] == ["mla_retrieval", "backbone", "zero_decay"]


def test_long_extension_blocks_before_train_without_4k_evidence(tmp_path, monkeypatch):
    marked = tmp_path / "step_00000100"
    monkeypatch.setattr(extension, "validate_stage", lambda args: setattr(args, "dcp", marked))
    monkeypatch.setattr(extension, "train", lambda *a, **kw: pytest.fail("Ungated training started"))
    with pytest.raises(SystemExit, match="2"):
        extension.main(["--checkpoint", str(tmp_path), "--dcp", str(marked), "--output", str(tmp_path / "out"),
                        "--data", str(tmp_path / "data.bin"), "--lengths", "32768", "--steps-per-stage", "1"])


def test_stage2_defaults_4k_without_rope_or_long_term_prior(tmp_path, monkeypatch):
    monkeypatch.setattr(e2e, "validate_stage", lambda *a, **kw: None)
    def capture(args, stage, *a, **kw):
        assert (args.seq_len, args.steps, args.warmup, args.lr) == (4096, 500, 50, 2e-5)
        assert not args.long_context_rope and args.slow_head_fraction == 0.
        assert args.needle_loss_weight == 8 and args.probe_every == 100
        assert kw["step_probe"] == e2e.probe_4k
    monkeypatch.setattr(e2e, "train", capture)
    e2e.main(["--checkpoint", str(tmp_path), "--dcp", str(tmp_path), "--output", str(tmp_path / "out"),
              "--data", str(tmp_path / "data.bin")])


@pytest.mark.parametrize("device_type", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_cached_probe_path_in_single_rank_fsdp(tmp_path, device_type):
    if device_type == "cuda" and not dist.is_nccl_available():
        pytest.skip("The CUDA sharded probe uses NCCL")
    from torch.distributed.device_mesh import init_device_mesh
    device = torch.device(device_type, 0) if device_type == "cuda" else torch.device("cpu")
    init_file = tmp_path / "probe_rank"
    dist.init_process_group("nccl" if device_type == "cuda" else "gloo",
                            init_method=init_file.as_uri(), world_size=1, rank=0)
    try:
        mesh = init_device_mesh(device_type, (1,))
        core = tiny().to(device)
        student = distill.shard_student(core, mesh, checkpoint_layers=True,
                                        mixed_precision=device_type == "cuda").eval()
        with torch.no_grad():
            prefix = torch.randint(0, 64, (1, 16), device=device)
            first = student(prefix, probe=True)
            next_ = first.logits[:, -1].argmax(-1, keepdim=True)
            second = student(next_, probe=True, probe_cache=first.cache)
            assert second.logits.shape == (1, 1, 64)
            assert second.logits.isfinite().all()
    finally:
        dist.destroy_process_group()


def test_needle_learning_moves_mla_weights_and_lowers_fixed_batch_loss():
    torch.manual_seed(914)
    learner = distill.StageModel(tiny(), checkpoint_layers=False)
    frozen_teacher = teacher()
    opt = torch.optim.AdamW(e2e.e2e_optimizer_groups(learner, .001))
    ids = torch.randint(0, 64, (2, 13))
    labels = ids.clone()
    labels[:, :8] = -100
    weights = torch.zeros(2, 13)
    weights[:, 8:10], weights[:, 10:] = 1, 8
    projection = next(layer["hybrid"].core.q_kv.weight
                      for layer in learner.core.layers if layer["hybrid"].use_attention)
    initial_weight = projection.detach().clone()
    losses = []
    for i in range(6):
        opt.zero_grad()
        loss = e2e.e2e_loss(learner, frozen_teacher, ids, labels, alpha=.5,
                            temperature=1.5, chunk=4, token_weights=weights)
        losses.append(loss.item())
        loss.backward()
        assert projection.grad is not None and projection.grad.isfinite().all()
        assert projection.grad.count_nonzero()
        opt.step()
    assert not torch.equal(projection, initial_weight)
    assert losses[-1] < losses[0]
