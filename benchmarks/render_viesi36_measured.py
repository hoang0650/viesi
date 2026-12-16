"""Render post-train H100 measurements without filling missing cells from the demo."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks import generate_paper_plots as plot


def make_inputs(v, n):
    if not (v or n):
        raise ValueError("At least one measured run report is required")
    for kind, report in (("vram", v), ("niah", n)):
        if report and (report.get("source") != "measured_on_final_checkpoint" or report.get("kind") != kind
                       or type(report.get("checkpoint", {}).get("step")) is not int):
            raise ValueError(f"{kind}: not a committed-checkpoint measurement report")
    if v and n and v["checkpoint"] != n["checkpoint"]:
        raise ValueError("Mismatching checkpoint provenance")
    report = v or n
    xs = [512, 2048, 8192, 32768, 131072, 262144, 524288, 1048576]
    nx, ds = [4096, 32768, 131072], [10, 50, 90]
    label = f"VIESI-8B BF16 • step {report['checkpoint']['step']:,}"
    remap = {r["context_tokens"]: r for r in v.get("rows", [])}
    mem = [remap.get(x, {}).get("peak_vram_gib")
           if remap.get(x, {}).get("status") == "measured" else None for x in xs]
    oom = [x for x in xs if remap.get(x, {}).get("status") == "oom"]
    cells = {}
    for row in n.get("rows", []):
        cells.setdefault((row["depth_pct"], row["context_tokens"]), []).append(row)

    def value(d, x):
        measured = [r for r in cells.get((d, x), []) if r.get("status") == "measured"]
        if not measured:
            return None
        if any(type(r.get("exact_match")) is not bool for r in measured):
            raise ValueError("Measured NIAH trial lacks a boolean exact_match")
        return sum(r["exact_match"] for r in measured) / len(measured)

    recall = [[value(d, x) for x in nx] for d in ds]
    recall_oom = [[d, x] for d in ds for x in nx if cells.get((d, x))
                  and all(r.get("status") == "oom" for r in cells[d, x])]
    return {"vram": {"context_lengths": xs, "models": {label: mem}, "gpu_limit_gib": report["gpu_limit_gib"],
                     "oom_contexts": {label: oom}},
            "niah": {"context_lengths": nx, "depths_pct": ds, "accuracy_matrix": recall,
                     "oom_cells": recall_oom},
            "ablation": {"benchmarks": ["Matched holdout"], "variants": {"Baseline": [None], "+RH": [None]}},
            "gates": {"mamba_decay_horizons": report.get("gates", {}).get("mamba_bias_only_half_life_tokens") or None,
                      "bias_only": True, "alpha_h": None}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vram", type=Path)
    p.add_argument("--niah", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    reports, provenance = {}, {}
    for name in ("vram", "niah"):
        path = getattr(a, name)
        entries = path.read_bytes() if path and path.exists() else None
        reports[name] = json.loads(entries) if entries else {}
        if entries:
            provenance[name] = {"file": path.name, "sha256": sha256(entries).hexdigest()}
    data = plot.validate(make_inputs(reports["vram"], reports["niah"]))
    nrows = reports.get("niah", {}).get("rows", [])
    n_done = [r for r in nrows if r.get("status") == "measured"]
    count_note = (f"NIAH: {sum(r['exact_match'] for r in n_done)}/{len(n_done)} exact match"
                  f" across {len(nrows)} planned synthetic trials; unrun trials excluded")
    note = f"Final layerwise checkpoint | {count_note} | N/M: not measured"
    if any(r.get("context_tokens") == 1048576 and r.get("status") == "timeout"
           for r in reports.get("vram", {}).get("rows", [])):
        note += " (1M: timeout, not OOM)"
    plot.render(data, a.out_dir, False, provenance, mode_note=note)


if __name__ == "__main__":
    main()
