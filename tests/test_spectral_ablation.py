import hashlib
import json
from pathlib import Path
from random import Random

import pytest
import torch

from benchmarks.bench_spectral import PAIRS, build, main, markdown
from benchmarks.spectral_cases import ABSENT, EOS, TASKS, evaluation_cases, examples, held_out
from scripts.llama3_to_viesi.common import make_config
from viesi.model.viesi_model import ViesiClient, ViesiConfig, ViesiModel
from viesi.model.ngram_memory import record_support
from viesi.reasoning.spectral_loss import GUESpectralLoss, projection_penalty


def test_no_new_default_sidecar_or_state_keys():
    cfg = make_config(64, 32, 4, 64, 4, 16, 2, (3,), True)
    cfg.global_retrieval_heads, cfg.sliding_window = 2, 7
    saved = cfg.to_dict()
    assert not any("spectral" in k or "complex" in k for k in saved["model"])
    assert not any("contraction" in k or "fixed_depth" in k for k in saved["recurrent_depth"])
    loaded = ViesiConfig.from_dict(saved)
    # Byte-for-byte sidecar from 0e9d77b. The old loader casts integer
    # verifier_loss_weight=0 to float, so test the two directions separately.
    expected = "1f41ddc20b9b9babcd85a6f9df30eab323aaf152aefc117e8a530f8629cd2699"
    assert hashlib.sha256(json.dumps(saved, indent=2).encode()).hexdigest() == expected
    assert loaded == cfg and saved == loaded.to_dict()
    torch.manual_seed(18)
    ref = ViesiModel(loaded)
    torch.manual_seed(18)
    cfg.spectral_loss = "gue"
    new = ViesiModel(cfg)
    new.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randint(64, (2, 16))
    before, after = ref(x, labels=x), new(x, labels=x, optimizer_step=31)
    assert torch.equal(before.logits, after.logits) and torch.equal(before.loss, after.loss)
    before.loss.backward()
    after.loss.backward()
    for a, b in zip(ref.parameters(), new.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad)


def test_lazy_gram_and_cadence_on_resume(monkeypatch):
    cfg = make_config(64, 32, 4, 64, 4, 12, 2, (3,), True)
    cfg.spectral_loss = "gue"
    cfg.spectral_loss_interval = 4
    model = ViesiModel(ViesiConfig.from_dict(cfg.to_dict()))
    seen = []
    original = torch.linalg.eigvalsh

    def check(x):
        seen.append((x.shape, x.dtype))
        return original(x)

    monkeypatch.setattr(torch.linalg, "eigvalsh", check)
    assert projection_penalty(model, 3) is None
    with torch.autocast("cpu", dtype=torch.bfloat16):
        penalty = projection_penalty(model, 4)
    penalty.backward()
    grad = model.layers[3]["hybrid"].core.q_kv.weight.grad
    assert torch.isfinite(grad).all() and grad[-12:].abs().sum() > 0 and not grad[:-12].any()
    assert model.layers[1]["hybrid"].core.q_kv.weight.grad is None
    assert seen == [((12, 12), torch.float32)]
    x = torch.randint(64, (1, 16))
    with pytest.raises(ValueError, match="optimizer_step"):
        model(x, labels=x)
    client = ViesiClient(model)
    opt = torch.optim.SGD(model.parameters(), lr=.001)
    client.fit_step(x, x, opt, optimizer_step=7)
    client.fit_step(x, x, opt, optimizer_step=8)
    assert len(seen) == 2
    with torch.inference_mode():
        model(x, labels=x)
    assert len(seen) == 2


@pytest.mark.parametrize("bad", ["nan", "error"])
def test_nonconvergent_solver_falls_back_with_finite_gradients(monkeypatch, bad):
    rows = torch.randn(8, 16, requires_grad=True)
    def fail(gram):
        if bad == "error":
            raise torch.linalg.LinAlgError("failed to converge")
        return gram.new_full((8,), float("nan"))
    monkeypatch.setattr(torch.linalg, "eigvalsh", fail)
    loss = GUESpectralLoss()(rows)
    torch.testing.assert_close(loss, (rows @ rows.T - torch.eye(8)).square().sum())
    loss.backward()
    assert rows.grad.abs().sum() > 0 and torch.isfinite(rows.grad).all()


def test_all_options_serialize_and_do_not_leak():
    cfg = build("contraction", 8).config
    cfg.spectral_rope = cfg.complex_ssm = "zeta"
    cfg.spectral_loss = "orthogonal"
    cfg.spectral_rope_scale = 8.
    saved = ViesiConfig.from_dict(cfg.to_dict())
    assert saved == cfg
    model = ViesiModel(saved).eval()
    x = torch.randint(64, (2, 69))
    with torch.inference_mode():
        orig = model(x)
        changed = x.clone()
        changed[:, 65:] = (x[:, 65:] + 1) % 64
        torch.testing.assert_close(orig.logits[:, :65], model(changed).logits[:, :65])
        cache = model.prefill(x[:, :-1], chunk_size=13).cache
        torch.testing.assert_close(orig.logits[:, -1:], model.decode_one_token(x[:, -1:], cache).logits,
                                   atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="long_context_rope"):
        model.configure_long_context(long_context_rope=True)
    cfg.use_mod = True
    with pytest.raises(ValueError, match="use_mod"):
        ViesiConfig.from_dict(cfg.to_dict())


def test_fact_split_updates_and_abstentions():
    rng = Random(9)
    train = [examples(rng, t, 64, 3, False)[0] for _ in range(40) for t in TASKS]
    test = evaluation_cases(64, 12)
    for group, split in ((train, False), (test, True)):
        for c in group:
            q = c.prompt[-2]
            assert all(held_out(k, v) == split for k, v in c.facts)
            values = [v for k, v in c.facts if k == q]
            assert c.answer == (*values[-1], EOS) if values else c.answer == (ABSENT, EOS)
            if c.task == "update":
                assert len(values) == 2 and values[0] != values[-1]
            if c.task == "duplicate":
                assert len(values) == 2 and values[0] == values[-1]
            assert (not values) == (c.task == "missing")
    assert not {c.prompt for c in train}.intersection(c.prompt for c in test)


def test_cpu_report_smoke(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setenv("VIESI_SSM_BACKEND", "pytorch")
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            main(["--output", str(path), "--steps", "5", "--samples", "3", "--interval", "5"])
        finally:
            torch.set_num_threads(threads)
    data = json.loads(path.read_text(encoding="utf-8"))
    text = path.with_suffix(".md").read_text(encoding="utf-8")
    rows = {r["variant"]: r for r in data["rows"]}
    for group in PAIRS:
        assert len({rows[k]["active_params"] for k in group}) == 1
    for name, row in rows.items():
        assert name in text and row["train_tok_s"] > 0
        assert [e["length"] for e in row["evaluations"]] == [64, 256, 512]
        assert all(e["scores"]["mqar"][1] == 12 for e in row["evaluations"])
    assert rows["gue"]["regularized_steps"] == 1
    assert len(data["index"]) == 2


def test_closed_records_use_whole_keys_and_return_none_on_missing():
    ids = torch.tensor([[3, 7, 8, 5, 20, 1, 3, 7, 8, 5, 21, 22, 1],
                        [3, 7, 9, 5, 20, 1, 3, 6, 8, 5, 21, 22, 1],
                        [3, 7, 8, 5, 20, 3, 6, 8, 5, 21, 22, 1, 1],
                        [3, 7, 8, 5, 1, 1, 3, 6, 8, 5, 21, 22, 1]])
    keys = torch.tensor([[7, 8]] * 4)
    assert record_support(ids, keys, record=3, separator=5, eos=1).tolist() == [True, False, False, False]
    model = build("real", 32)
    model.configure_ngram_memory(gain=16., order=3, window=10, copy_gain=16., latest=True)
    client = ViesiClient(model)
    opts = dict(record=3, query=4, separator=5, eos=1, max_new_tokens=5)
    assert client.lookup_records(ids, keys, **opts) == [[21, 22, 1], None, None, None]
    assert client.lookup_records(ids[1:], keys[1:], **opts) == [None] * 3
    with pytest.raises(ValueError, match="distinct"):
        client.lookup_records(ids, keys, **{**opts, "query": 3})


def test_cpu_evidence_matches_report_and_distinguishes_raw_abstention():
    base = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"

    def read(name):
        return json.loads((base / "evidence" / name).read_text(encoding="utf-8"))

    trials = read("v039_spectral_cpu.json")
    assert markdown(trials) == (base / "v039_spectral_cpu.md").read_text(encoding="utf-8")
    original = {r["seed"]: r for r in trials["rows"] if r["variant"] == "real"}
    guard = read("v039_closed_lookup_cpu.json")
    assert set(original) == {r["seed"] for r in guard["rows"]} == {73, 101}
    for row in guard["rows"]:
        assert row["loss"] == original[row["seed"]]["loss"]
        assert {r["format"] for r in row["gguf"]} == {"bf16", "q8_0"}
        for test in [row["evaluations"][-1], *(r["evaluation"] for r in row["gguf"])]:
            assert test["length"] == 4096
            assert test["raw"]["scores"]["missing"] == [0, 12]
            assert test["closed"]["returned_none"] == 12
            assert test["closed"]["scores"]["false_abstain"] == [0, 84]
            assert test["closed"]["scores"]["by_digits"] == {"1": [19, 19], "3": [31, 31], "7": [34, 34]}
    gguf = read("v039_native_gguf_cpu.json")
    assert gguf["parameters"] == 1_060_376
    assert all(s["elements"] == 8_489_181_184 and s["tensors"] == 431 for s in gguf["estimates_8b"])
