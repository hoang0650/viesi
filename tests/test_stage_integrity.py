"""Exercise the same model construction and curriculum gates as torchrun."""
import json
from types import SimpleNamespace

import pytest
import torch

from scripts.llama3_to_viesi.common import make_config
from scripts.qwen3_to_viesi import distill_e2e as stage
from scripts.qwen3_to_viesi import extend_context_1m as extension


def test_resume_rejects_shape_compatible_config_drift(tmp_path, monkeypatch):
    cfg = make_config(64, 32, 4, 64, 4, 16, 2, (3,), True)
    output = tmp_path / "output"
    output.mkdir()
    (tmp_path / "viesi_config.json").write_text(json.dumps(cfg.to_dict()))
    cfg.long_context_rope = True
    cfg.sliding_window = 256
    (output / "viesi_config.json").write_text(json.dumps(cfg.to_dict()))
    args = stage.stage_parser("test").parse_args([
        "--checkpoint", str(tmp_path), "--output", str(output), "--dcp", str(tmp_path), "--resume"])
    monkeypatch.setattr(stage, "shard_student", lambda *a, **k: pytest.fail("sharded changed model"))
    with pytest.raises(ValueError, match="resume.*config"):
        stage.make_student(args, None, torch.device("cpu"))


def test_long_sft_cannot_skip_retrieval_gate(tmp_path, monkeypatch):
    source = tmp_path / "step_00000100"
    source.mkdir()
    monkeypatch.setattr(extension, "validate_stage", lambda args: None)
    monkeypatch.setattr(extension, "train", lambda *a, **k: pytest.fail("started ungated SFT"))
    with pytest.raises(SystemExit, match="2"):
        extension.main(["--checkpoint", str(tmp_path), "--dcp", str(source), "--sft",
                        "--data", str(tmp_path / "sft.jsonl"), "--steps-per-stage", "1",
                        "--output", str(tmp_path / "sft")])


def test_sft_rechecks_the_source_of_the_committed_extension(tmp_path, monkeypatch):
    original = tmp_path / "stage2" / "step_00000500"
    source = tmp_path / "extension" / "step_00000020"
    source.mkdir(parents=True)
    signature = {"stage": "extension", "dcp": str(original), "gate_report": "None"}
    (source.parent / "resume.json").write_text(json.dumps({
        "version": 2, "progress": {"step": 20}, "signature": json.dumps(signature)}))
    args = SimpleNamespace(sft=True, dcp=source, gate_report=None, require_4k_gate=.9)
    calls = []
    monkeypatch.setattr(extension, "require_gate", lambda *a: calls.append(a))
    extension.check_source_gate(args)
    assert calls == [(original / "recall_gate_4k.json", original, .9)]
    args.dcp = source.parent / "step_00000021"
    with pytest.raises(ValueError, match="committed"):
        extension.check_source_gate(args)
