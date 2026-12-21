import json

import pytest
import torch
import torch.distributed.checkpoint as dcp

gguf = pytest.importorskip("gguf")

from scripts.llama3_to_viesi.common import make_config, save_core
from scripts.qwen3_to_viesi.native_gguf import convert, estimate, load_gguf, main, verify
from viesi import ViesiModel


def tiny(spectral=False):
    torch.manual_seed(338)
    cfg = make_config(64, 32, 4, 64, 4, 12, 2, (3,), True)
    if spectral:
        cfg.spectral_rope = "zeta"
        cfg.complex_ssm = "zeta"
    return ViesiModel(cfg).eval()


@pytest.mark.parametrize("fmt", ["f32", "bf16", "q8_0"])
@pytest.mark.parametrize("spectral", [False, True])
@torch.inference_mode()
def test_round_trip(tmp_path, fmt, spectral):
    model = tiny(spectral)
    ids = torch.randint(64, (2, 26))
    save_core(model, tmp_path)
    path = tmp_path / "test.gguf"
    report = convert(tmp_path, path, fmt)
    assert path.read_bytes()[:4] == b"GGUF"
    assert report["tensor_bytes"] < path.stat().st_size
    loaded, info = load_gguf(path)
    assert loaded.config == model.config and info["format"] == fmt
    assert info["tensors"] == len(model.state_dict())
    if fmt == "q8_0":
        assert report["types"]["Q8_0"] > 0 and report["types"]["BF16"] > 0
        assert report["tensor_bytes"] < estimate(model.config, "bf16")["tensor_bytes"]
    for name, t in loaded.state_dict().items():
        if fmt == "f32" or t.ndim != 2:
            assert torch.equal(t, model.state_dict()[name])
    if fmt == "bf16":
        for p in model.parameters():
            if p.ndim == 2:
                p.copy_(p.bfloat16().float())
    ref, got = model(ids).logits, loaded(ids).logits
    if fmt == "q8_0":
        assert (got - ref).abs().max() < .1
    else:
        assert torch.equal(got, ref)
    assert len(verify(path)["token_ids"]) == 2


def test_stream_committed_step_only(tmp_path, capsys):
    model = tiny()
    directory = tmp_path / "step_00000009"
    state = {"core." + k: v for k, v in model.state_dict().items()}
    dcp.save({"model": state, "optim": {"other": torch.full((5,), float("nan"))}},
             checkpoint_id=directory, no_dist=True)
    (tmp_path / "viesi_config.json").write_text(json.dumps(model.config.to_dict()))
    (tmp_path / "resume.json").write_text(json.dumps({"version": 2, "progress": {"step": 9}}))
    (tmp_path / "step_00000010").mkdir()
    path = tmp_path / "test.gguf"
    tok = tmp_path / "tokenizer.json"
    tok.write_text('{"model":{"type":"WordLevel","vocab":{"a":0}}}')
    main(["convert", str(tmp_path), str(path), "--format", "f32", "--tokenizer", str(tok)])
    assert json.loads(capsys.readouterr().out)["source"] == "dcp"
    result, info = load_gguf(path)
    assert info["step"] == 9 and info["embedded_tokenizer"]
    for key, value in result.state_dict().items():
        assert torch.equal(value, state["core." + key])
    main(["verify", str(path), "--ids", "3", "5"])
    assert len(json.loads(capsys.readouterr().out)["token_ids"]) == 2
    with pytest.raises(FileExistsError):
        convert(tmp_path, path)


def test_invalid_source_never_published(tmp_path):
    model = tiny()
    path = tmp_path / "test.gguf"
    bad = model.state_dict()
    bad.pop("layers.0.hybrid.core.dt_bias")
    save_core(model, tmp_path, bad)
    with pytest.raises(ValueError, match="keys mismatch"):
        convert(tmp_path, path)
    with torch.no_grad():
        model.final_norm.weight.fill_(float("inf"))
    save_core(model, tmp_path)
    with pytest.raises(ValueError, match="Non-finite"):
        convert(tmp_path, path)
    assert not path.exists()


def test_q8_streaming_block_boundaries_are_byte_exact(tmp_path, monkeypatch):
    from scripts.qwen3_to_viesi import native_gguf

    monkeypatch.setattr(native_gguf, "BLOCK", 96)
    model = tiny()
    save_core(model, tmp_path)
    path = tmp_path / "blocks.gguf"
    convert(tmp_path, path, "q8_0")
    for item in gguf.GGUFReader(path).tensors:
        if item.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            ref = gguf.quantize(model.state_dict()[item.name].numpy(), item.tensor_type)
            assert item.data.tobytes() == ref.tobytes()


@torch.inference_mode()
def test_bitlinear_rebuild_and_reject_aliased_offsets(tmp_path, monkeypatch):
    cfg = tiny().config
    cfg.use_bitlinear = cfg.mod_moe.use_bitlinear = True
    model = ViesiModel(cfg).eval()
    save_core(model, tmp_path)
    path = tmp_path / "bits.gguf"
    convert(tmp_path, path, "f32")
    restored, _ = load_gguf(path)
    ids = torch.tensor([[1, 3, 5]])
    assert torch.equal(model(ids).logits, restored(ids).logits)
    corrupted = gguf.GGUFReader(path)
    corrupted.tensors[1] = corrupted.tensors[1]._replace(data_offset=corrupted.tensors[0].data_offset)
    monkeypatch.setattr(gguf, "GGUFReader", lambda *a, **kw: corrupted)
    with pytest.raises(ValueError, match="Overlapping"):
        load_gguf(path)
