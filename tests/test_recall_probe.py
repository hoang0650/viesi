import json
import re

import pytest

from scripts.qwen3_to_viesi.recall_probe import (
    output_diagnostics, require_gate, repetition_4gram, run_probe, write_gate_evidence,
)


class Chars:
    eos_token_id = 0

    def get_vocab(self):
        return {}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def test_probe_logging_and_gate(tmp_path):
    emitted = []

    def generate(ids):
        assert len(ids) == 4096
        key = re.search(r"The secret access code is (\d+)", Chars().decode(ids))[1]
        return list(map(ord, key)) + [0] + list(map(ord, "ignored"))

    report = run_probe(Chars(), generate, emit=emitted.append)
    assert report["accuracy"] == 1.0
    assert report["output_diagnostics"] == json.loads(emitted[-1])["output_diagnostics"]
    assert len(emitted) == 4
    assert {json.loads(x)["probe_raw"]["depth_pct"] for x in emitted[:3]} == {10, 50, 90}
    assert repetition_4gram([1] * 8) == 0.8
    ckpt = tmp_path / "step_00000100"
    ckpt.mkdir()
    (ckpt / ".metadata").write_bytes(b"metadata")
    (ckpt / "__0_0.distcp").write_bytes(b"weights")
    (tmp_path / "viesi_config.json").write_text('{"model":{"long_context_rope":false}}', encoding="utf-8")
    (tmp_path / "resume.json").write_text(json.dumps({
        "version": 2, "progress": {"step": 100},
        "signature": json.dumps({"stage": "end2end", "seq_len": "4096"})
    }), encoding="utf-8")
    out = tmp_path / "evidence.json"
    write_gate_evidence(report, ckpt, out)
    assert require_gate(out, ckpt, .8) == 1
    with pytest.raises(ValueError, match="threshold"):
        require_gate(out, ckpt, .7)
    payload = json.loads(out.read_text(encoding="utf-8"))
    payload["probe"]["rows"][0]["raw_output"] = "incorrect"
    out.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="raw output"):
        require_gate(out, ckpt, .8)
    write_gate_evidence(report, ckpt, out)
    (ckpt / ".metadata").write_bytes(b"changed")
    with pytest.raises(ValueError, match="different checkpoint"):
        require_gate(out, ckpt, .8)


def test_format_and_repetition_do_not_count_as_retrieval():
    rows = [{"raw_output": answer, "target": "7123456"}
            for answer in ("7999444", " 7999444\n", "7123456x", "", "3999444")]
    assert output_diagnostics(rows) == {
        "seven_digit_outputs": 3, "seven_digit_first_matches": 2,
        "unique_outputs": 4, "most_common_output_count": 2,
    }


@pytest.mark.parametrize("passed", [9, 10])
def test_gate_requires_ten_of_twelve_recomputed_exact_answers(tmp_path, monkeypatch, passed):
    from scripts.qwen3_to_viesi import recall_probe

    def generate(ids):
        target = re.search(r"The secret access code is (\d+)", Chars().decode(ids))[1]
        return list(map(ord, target if next(correct) else target + "x"))

    correct = iter([i < passed for i in range(12)])
    report = run_probe(Chars(), generate, emit=None)
    report.pop("output_diagnostics")  # Old reports predate the optional summary.
    monkeypatch.setattr(recall_probe, "checkpoint_identity", lambda _: {"step": 100})
    evidence = tmp_path / "recall_gate_4k.json"
    evidence.write_text(json.dumps({"checkpoint": {"step": 100}, "probe": report}), encoding="utf-8")
    if passed == 10:
        assert require_gate(evidence, tmp_path, .8) == 10 / 12
    else:
        with pytest.raises(ValueError, match="4K gate failed"):
            require_gate(evidence, tmp_path, .8)
