import json

import pytest

pytest.importorskip("matplotlib")
from PIL import Image
from benchmarks import generate_paper_plots as plots


def test_demo_produces_five_watermarked_300dpi_pngs(tmp_path):
    assert plots.main(["--demo", "--out-dir", str(tmp_path)]) == 0
    index = json.loads((tmp_path / "plot_manifest_demo.json").read_text())
    assert index["source"] == "synthetic_demo"
    assert len(index["figures"]) == 5 and index["inputs"] == {}
    for name in index["figures"]:
        assert name.endswith("_demo.png")
        with Image.open(tmp_path / name) as png:
            assert png.format == "PNG"
            assert all(abs(dpi - 300) < .05 for dpi in png.info["dpi"])
            assert "NOT A BENCHMARK" in png.info["Description"]
            assert png.width >= 2400


def test_custom_json_path_and_hashes(tmp_path, monkeypatch):
    supplied = plots.demo_data()
    args = ["--out-dir", str(tmp_path / "out")]
    for key, data in supplied.items():
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(data))
        args.extend([f"--{key}_json", str(path)])
    calls = []
    monkeypatch.setattr(plots, "render", lambda trend, out, demo, sources: calls.append((demo, sources)) or [])
    assert plots.main(args) == 0
    demo, sources = calls[0]
    assert not demo and list(sources) == ["vram", "niah", "ablation", "gates"]
    assert all(len(row["sha256"]) == 64 for row in sources.values())
    path = tmp_path / "niah.json"
    path.write_text('{"mode": "mock"}')
    with pytest.raises(SystemExit) as exc:
        plots.main(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("bad", ("duplicate_context", "bad_depth", "bad_shape", "fake_oom", "bad_gate"))
def test_invalid_input_fails_closed(bad):
    d = plots.demo_data()
    if bad == "duplicate_context":
        d["vram"]["context_lengths"][1] = 512
    elif bad == "bad_depth":
        d["niah"]["depths_pct"][-1] = 101
    elif bad == "bad_shape":
        d["niah"]["accuracy_matrix"][0].pop()
    elif bad == "fake_oom":
        d["vram"]["oom_contexts"]["Example GPU A"] = [512]
    else:
        d["gates"]["alpha_h"][0] = -0.5
    with pytest.raises(ValueError):
        plots.validate(d)
