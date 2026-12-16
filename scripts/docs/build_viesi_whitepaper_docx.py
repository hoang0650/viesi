"""Build an English evidence companion from the shipped 8B measurement snapshots."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def build(evidence, output):
    from docx import Document
    from docx.shared import Inches
    def read(name):
        return json.loads((evidence / name).read_text(encoding="utf-8"))
    vram = read("measured_vram.json")
    score = read("measured_niah_riemann_summary.json")
    training = read("training_telemetry.json")
    assert vram["checkpoint"]["step"] == score["checkpoint"] == training["committed_step"]
    doc = Document()
    doc.add_heading("VIESI-8B | Reproducible Evidence Companion", 0)
    doc.add_paragraph("These tables document the separate v0.4.0 checkpoint; this repository branch retains the v0.3.8 runtime.")
    doc.add_paragraph(f"Committed step: {training['committed_step']:,}. Training tokens: {training['latest']['tokens']:,}.")
    grid = doc.add_table(rows=1, cols=3)
    grid.style = "Table Grid"
    def fill(row, values):
        for cell, value in zip(row.cells, values):
            cell.text = str(value)
    fill(grid.rows[0], ["Context tokens", "Peak allocated VRAM (GiB)", "Prefill (s)"])
    for r in vram["rows"]:
        if r["status"] == "measured":
            values = [f"{r['context_tokens']:,}", f"{r['peak_vram_gib']:.2f}", f"{r['prefill_seconds']:.3f}"]
        else:
            values = [f"{r['context_tokens']:,}", r["status"], "Not measured"]
        fill(grid.add_row(), values)
    for key, label in [("niah", "NIAH"), ("riemann", "Riemann and number theory")]:
        n = score[key]
        doc.add_paragraph(f"{label}: {n['correct']}/{n['measured']} exact match ({n['planned']} planned).")
    doc.add_paragraph("A matched RH ablation and learned spectral gates were not measured.")
    fig = ROOT / "docs/benchmarks/v040-measured/viesi_8b_dashboard.png"
    if fig.is_file():
        doc.add_picture(str(fig), width=Inches(6))
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "docs/benchmarks/evidence")
    parser.add_argument("--output", type=Path, default=Path("viesi8b-evidence.docx"))
    a = parser.parse_args()
    build(a.evidence, a.output)

if __name__ == "__main__":
    main()
