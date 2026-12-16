"""Validate links, shipped evidence, and runnable documentation utilities."""
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/benchmarks/evidence"

def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))

def test_assets_and_readme_entrypoints_are_present():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for link in re.findall(r"!\[[^\]]+\]\(([^)]+)\)", text):
        if "://" in link:
            # PyPI cannot resolve repo-relative README image URLs. Allow only
            # the version-pinned architecture asset from this same repository.
            published = re.fullmatch(
                r"https://raw\.githubusercontent\.com/hoang0650/viesi/"
                r"[0-9a-f]{40}/(assets/viesi_8b_architecture_v039\.png)",
                link,
            )
            assert published, link
            local = ROOT / published.group(1)
            assert local.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), local
        else:
            assert (ROOT / link).is_file(), link
    pdf = ROOT / "assets/VIESI_8B_Research_Technical_Report_EN.pdf"
    assert pdf.name in text
    assert pdf.read_bytes().startswith(b"%PDF-")
    paths = ["benchmarks/bench_v038.py", "benchmarks/bench_niah_v038.py",
             "benchmarks/render_viesi36_measured.py", "benchmarks/generate_paper_plots.py",
             "tests/test_038.py", "tests/test_pqc_artifact.py", "tests/test_paper_plots.py",
             "tests/test_docs_bundle.py", "scripts/docs/build_viesi_whitepaper_docx.py"]
    assert all((ROOT / path).is_file() for path in paths)

def test_measurements_have_matching_checkpoint_and_denominators():
    vr = read("measured_vram.json")
    ns = read("measured_niah_expanded.json")
    rs = read("measured_niah_riemann_summary.json")
    tr = read("training_telemetry.json")
    cpu = read("gguf_cpu_verified.json")
    assert vr["checkpoint"] == ns["checkpoint"]
    assert vr["checkpoint"]["step"] == rs["checkpoint"] == tr["committed_step"] == cpu["checkpoint_step"] == 19530
    assert len(vr["rows"]) == 8 and all(r["status"] == "measured" for r in vr["rows"])
    assert vr["rows"][-1]["context_tokens"] == 1048576
    assert round(vr["rows"][-1]["peak_vram_gib"], 2) == 42.50
    assert tr["latest"]["tokens"] == sum(tr["manifest"]["sources"].values()) == 79994880
    assert len(ns["rows"]) == rs["niah"]["measured"] == 45
    assert sum(r["exact_match"] is True for r in ns["rows"]) == rs["niah"]["correct"] == 0
    assert all(r["status"] == "measured" for r in ns["rows"])
    assert all("response" not in r and "target" not in r for r in ns["rows"])
    assert rs["riemann"]["measured"] == 24 and rs["riemann"]["correct"] == 0
    assert rs["rh_ablation"]["status"] == "not_measured"
    assert cpu["bytes"] == 16994651168 and cpu["cpu_smoke"]["finite_logits"]

def test_evidence_companion_generates_a_word_file(tmp_path):
    import pytest
    pytest.importorskip("docx")
    out = tmp_path / "evidence.docx"
    subprocess.run([sys.executable, "scripts/docs/build_viesi_whitepaper_docx.py",
                    "--output", str(out)], cwd=ROOT, check=True)
    with zipfile.ZipFile(out) as z:
        text = " ".join(ET.fromstring(z.read("word/document.xml")).itertext())
        assert all(x in text for x in ("19,530", "79,994,880", "42.50", "0/45", "0/24"))
