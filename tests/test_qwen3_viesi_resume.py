"""Qwen3-specific 36-layer transplant and strict FSDP resume regression tests."""
import argparse
import json
import os

import numpy as np
import pytest
import torch

from test_fsdp_resume_parity import TinyTokenizer, assert_fsdp_resume_parity
from scripts.llama3_to_viesi.common import config_dict, make_config
from scripts.qwen3_to_viesi.distill_qwen3 import validate_checkpoint
from scripts.qwen3_to_viesi.prepare_mix import adapt, packed_rows, write_mix
from scripts.qwen3_to_viesi.transplant_qwen3 import ATTENTION, GLOBAL, config_36
from viesi import ViesiModel


def tiny_qwen(device):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(13)
    teacher = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, tie_word_embeddings=False,
    )).eval().requires_grad_(False)
    return teacher.to(device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)


@pytest.mark.parametrize("device_type", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or os.name == "nt", reason="CUDA FSDP requires Linux/NCCL")),
])
@pytest.mark.parametrize("stage,lora", [("layerwise", 0), ("end2end", 0), ("end2end", 4)])
def test_qwen3_resume(stage, lora, device_type, tmp_path, monkeypatch, capsys):
    assert_fsdp_resume_parity(stage, lora, device_type, tmp_path, monkeypatch, capsys,
                              teacher_factory=tiny_qwen)


def test_full_layout_and_checkpoint_guard(tmp_path):
    cfg = config_36()
    assert cfg.vocab_size == 151936 and cfg.vocab_size % 128 == 0
    assert cfg.sliding_window == 512 and cfg.num_layers == 36
    with torch.device("meta"):
        model = ViesiModel(cfg)
    assert tuple(i for i, block in enumerate(model.layers) if block["hybrid"].use_attention) == ATTENTION
    assert tuple(i for i, block in enumerate(model.layers)
                 if getattr(block["hybrid"].core, "use_global_mla", False)) == GLOBAL
    assert sum(p.numel() for p in model.parameters()) == 8_489_181_184
    assert len(model.state_dict()) == 431
    keys = tuple(model.state_dict())
    model.configure_long_context(long_context_rope=True, global_kv_dtype="fp8")
    assert tuple(model.state_dict()) == keys
    rev = "1" * 40
    (tmp_path / "viesi_config.json").write_text(json.dumps(config_dict(cfg)), encoding="utf-8")
    (tmp_path / "transplant.json").write_text(json.dumps({
        "teacher": "Qwen/Qwen3-8B", "revision": rev, "student_to_teacher": list(range(36)),
        "attention_layers": list(ATTENTION), "global_layers": list(GLOBAL),
    }), encoding="utf-8")
    args = argparse.Namespace(checkpoint=tmp_path, teacher="Qwen/Qwen3-8B", teacher_revision=rev)
    validate_checkpoint(args)
    args.teacher_revision = "2" * 40
    with pytest.raises(ValueError, match="revision"):
        validate_checkpoint(args)
    legacy = make_config(qk_norm=True)
    (tmp_path / "viesi_config.json").write_text(json.dumps(config_dict(legacy)), encoding="utf-8")
    with pytest.raises(ValueError, match="num_layers"):
        validate_checkpoint(args)


def test_mix_exact_source_quotas_and_determinism(tmp_path):
    def stream(value):
        return iter([np.full(4, value)] * 6)
    def pack(file):
        return write_mix(file, [stream(2), stream(3), stream(4)], tokens=40,
                         block=4, weights=(50, 30, 20), provenance={})
    first = tmp_path / "first.bin"
    a = pack(first)
    assert a == pack(tmp_path / "second.bin")
    assert a["sources"] == {"general": 20, "math": 12, "code": 8}
    rows = np.fromfile(first, dtype="<u4").reshape(-1, 4)
    assert list(rows[:3, 0]) == [2, 3, 4]
    assert np.all(rows == rows[:, :1])


def test_mix_adapters_and_eos():
    class FakeTokenizer(TinyTokenizer):
        def __call__(self, batch, **kwargs):
            return {"input_ids": [self.encode(text) for text in batch]}
    output = packed_rows([{"text": "3 4"}, {"text": "5"}, {"text": "6 7"}],
                         "general", FakeTokenizer(), 4)
    assert [chunk.tolist() for chunk in output] == [[3, 4, 1, 5], [1, 6, 7, 1]]
    assert adapt({"problem": "Question", "generated_solution": "Answer"}, "math") == (
        "Problem:\nQuestion\n\nSolution:\nAnswer")
    assert adapt({"content": "print(1)"}, "code") == "print(1)"
    assert adapt({"problem": "Question"}, "math") is None
