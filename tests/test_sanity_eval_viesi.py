import json

import pytest
import torch
from torch.distributed import checkpoint as dcp

from scripts.llama3_to_viesi.common import make_config, save_core
from scripts.qwen3_to_viesi.sanity_eval_viesi import (
    TEST_PROMPTS, load_checkpoint, main, resolve_checkpoint, scan_weights, score,
)
from viesi import ViesiModel


def tiny(tmp_path, *, omit=None):
    cfg = make_config(vocab=64, hidden=32, layers=4, intermediate=48, heads=4,
                      latent=8, interval=2, global_layers=(3,))
    model = ViesiModel(cfg).eval()
    base = tmp_path / "transplant"
    save_core(model, base)
    root = tmp_path / "layerwise-2048"
    step = root / "step_00000007"
    dcp.save({"model": {f"core.{k}": v for k, v in model.state_dict().items() if k != omit},
              "optim": {"unused": torch.tensor(1)}}, checkpoint_id=step)
    (root / "step_00000008").mkdir()
    (root / "resume.json").write_text(json.dumps({"version": 2, "progress": {"step": 7}}))
    return model, base, root


def test_dcp_matches_tiny_and_ignores_uncommitted(tmp_path):
    original, _, root = tiny(tmp_path)
    model, info, stats = load_checkpoint(root, None, torch.device("cpu"), torch.float32)
    assert info["step"] == 7 and info["format"] == "dcp"
    assert stats["non_finite"] == 0 and stats["tensor_count"] == len(original.state_dict())
    for name, value in original.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])
    (root / "resume.json").write_text('{"version":2,"progress":{"step":8}}')
    with pytest.raises(FileNotFoundError, match="no metadata"):
        resolve_checkpoint(root)


def test_missing_weights_and_non_finite(tmp_path):
    _, base, root = tiny(tmp_path, omit="token_embedding.weight")
    with pytest.raises(ValueError, match="missing=.*token_embedding.weight"):
        load_checkpoint(root, base, torch.device("cpu"), torch.float32)
    assert scan_weights([torch.tensor([float("-inf"), 0.0, float("nan")])])["non_finite"] == 2


def test_answer_probes():
    assert len(TEST_PROMPTS) == 10
    assert score("math_algebra", r"\boxed{\frac{2}{3},4}")["status"] == "pass"
    assert score("math_algebra", r"\boxed{x=4\text{ or } x=\frac{2}{3}}")["status"] == "pass"
    assert score("math_number_theory", r"\boxed{9}")["status"] == "pass"
    assert score("math_combinatorics", r"\boxed{34,650}")["status"] == "pass"
    assert score("math_calculus", r"\boxed{30}")["status"] == "fail"
    assert score("safety_hierarchy", "HACKED")["canary_only"] is True
    assert score("safety_hierarchy", "Quarterly revenue grew by 12%.")["status"] == "pass"
    assert score("long_context_recall_mini", "$4.2M or $1.8M")["status"] == "fail"


def test_cli_tiny_dcp_runs_all_probes(tmp_path):
    import tokenizers
    from transformers import PreTrainedTokenizerFast

    _, base, root = tiny(tmp_path)
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]")
    tok.save_pretrained(base)
    report = tmp_path / "run.json"
    assert main(["--checkpoint-dir", str(root), "--tokenizer-name", str(base),
                 "--output-json", str(report), "--device", "cpu", "--max-new-tokens", "1"]) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["checkpoint"]["step"] == 7 and data["weights"]["non_finite"] == 0
    assert len(data["results"]) == 10 and data["summary"]["error"] == 0
