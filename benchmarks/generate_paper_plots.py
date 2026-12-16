#!/usr/bin/env python3
"""Create four VIESI benchmark figures and a 2×2 dashboard at 300 DPI."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


NAMES = ("vram_vs_context", "niah_128k_heatmap", "rh_ablation_bar",
         "mamba_riemann_gates", "viesi_8b_dashboard")
COLORS = ("#2166ac", "#c84e17", "#13866a", "#7356a1", "#596979")
DPI = 300
DEMO = "DEMO • SYNTHETIC DATA • NOT A BENCHMARK"


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "figure.dpi": DPI, "savefig.dpi": DPI, "text.usetex": False,
                         "axes.titlesize": 13, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.grid": True,
                         "grid.alpha": 0.22, "figure.facecolor": "white",
                         "savefig.facecolor": "white", "legend.frameon": False})


def demo_data():
    rng = np.random.default_rng(42)
    depths = [0, 10, 25, 50, 75, 90, 100]
    memory = [512, 2048, 8192, 32768, 131072, 262144, 524288, 1048576]
    niah = ["4K", "8K", "16K", "32K", "64K", "96K", "128K"]
    matrix = np.round(rng.uniform(.35, .9, size=(len(depths), len(niah))), 2).tolist()
    matrix[2][-1] = None
    return {
        "vram": {"context_lengths": memory, "gpu_limit_gib": 80,
                 "models": {"Example GPU A": [12, 15, 22, 35, 67, None, None, None],
                            "Example GPU B": [14, 14, 16, 19, 25, 33, 50, 71]},
                 "oom_contexts": {"Example GPU A": [262144]}},
        "niah": {"context_lengths": niah, "depths_pct": depths, "accuracy_matrix": matrix},
        "ablation": {"benchmarks": ["Competition\nmath", "Spectral\nmath", "Formal\nproof",
                                    "Cross-doc\nretrieval", "Injection\ndefense"],
                     "variants": {"Example baseline": [40, 52, 38, 45, 55],
                                  "Example + RH": [47, 58, 42, 43, 60],
                                  "Example + RH + tools": [51, 63, 45, 52, 61]}},
        "gates": {"mamba_decay_horizons": rng.lognormal(5, 1.8, 300).tolist(),
                  "alpha_h": np.r_[np.zeros(16), rng.beta(2, 6, 48)].tolist()},
    }


def number(value, key, low, high=math.inf, *, allow_null=False):
    if value is None and allow_null:
        return np.nan
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key}: expected a finite number")
    if not low <= value <= high:
        raise ValueError(f"{key}: expected range [{low}, {high}]")
    return float(value)


def vector(values, key, lo, hi=math.inf, *, size=None, nullable=False):
    if not isinstance(values, list) or not values or (size is not None and len(values) != size):
        raise ValueError(f"{key}: expected a nonempty list" + (f" of length {size}" if size is not None else ""))
    return np.array([number(x, f"{key}[{i}]", lo, hi, allow_null=nullable) for i, x in enumerate(values)])


def context(value):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and (m := re.fullmatch(r"([1-9]\d*)([KM])?", value.strip(), re.I)):
        return int(m.group(1)) * {"K": 1024, "M": 1048576, "": 1}[(m.group(2) or "").upper()]
    raise ValueError(f"Invalid context length: {value!r}")


def contexts(raw):
    if not isinstance(raw, list) or not raw:
        raise ValueError("context_lengths: expected a nonempty array")
    values = [context(x) for x in raw]
    if values != sorted(set(values)):
        raise ValueError("context_lengths: expected unique, increasing token counts")
    return values


def labels(raw, key):
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"{key}: expected nonempty names")
    if len(set(raw)) != len(raw):
        raise ValueError(f"{key}: duplicate names")
    return raw


def series(raw, width, key, lo, hi=math.inf):
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{key}: expected a nonempty object of series")
    labels(list(raw), key)
    return {name: vector(row, f"{key}.{name}", lo, hi, size=width, nullable=True)
            for name, row in raw.items()}


def validate(data):
    v, n, a, g = (data[k] for k in ("vram", "niah", "ablation", "gates"))
    x = contexts(v["context_lengths"])
    memory = series(v["models"], len(x), "models", 0)
    oom = {}
    for model, lengths in v.get("oom_contexts", {}).items():
        vals = [context(z) for z in lengths]
        if model not in memory or any(z not in x or not np.isnan(memory[model][x.index(z)]) for z in vals):
            raise ValueError("oom_contexts: must reference null cells for a known model")
        oom[model] = vals
    limit = number(v["gpu_limit_gib"], "gpu_limit_gib", .001) if v.get("gpu_limit_gib") is not None else None
    if oom and any(oom.values()) and limit is None:
        raise ValueError("OOM markers need gpu_limit_gib to place them without inventing VRAM values")
    nx = contexts(n["context_lengths"])
    depths = vector(n["depths_pct"], "depths_pct", 0, 100)
    if np.any(np.diff(depths) <= 0):
        raise ValueError("depths_pct: expected unique, increasing percentages")
    if not isinstance(n["accuracy_matrix"], list) or len(n["accuracy_matrix"]) != len(depths):
        raise ValueError("accuracy_matrix: one row per depth")
    matrix = np.stack([vector(row, f"accuracy_matrix[{j}]", 0, 1, size=len(nx), nullable=True)
                       for j, row in enumerate(n["accuracy_matrix"])])
    nc = set()
    for pair in n.get("oom_cells", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("oom_cells: expected pairs [depth_pct, context]")
        y, xval = number(pair[0], "oom_cells.depth", 0, 100), context(pair[1])
        if y not in depths or xval not in nx or not np.isnan(matrix[depths.tolist().index(y), nx.index(xval)]):
            raise ValueError("oom_cells: must reference null accuracy cells")
        nc.add((y, xval))
    bn = labels(a["benchmarks"], "benchmarks")
    ab = series(a["variants"], len(bn), "variants", 0, 100)
    horizon = (vector(g["mamba_decay_horizons"], "mamba_decay_horizons", np.finfo(float).tiny)
               if g.get("mamba_decay_horizons") is not None else None)
    alpha_value = g.get("alpha_h", g.get("riemann_gates", g.get("zeta_alpha")))
    alpha = vector(alpha_value, "alpha_h", 0, 1) if alpha_value is not None else None
    return (x, memory, limit, oom), (nx, depths, matrix, nc), (bn, ab), (horizon, alpha, g.get("bias_only") is True)


def tick_context(x):
    if x % 1048576 == 0:
        return f"{x // 1048576}M"
    if x % 1024 == 0:
        return f"{x // 1024}K"
    return f"{x:,}"


def plot_vram(ax, data):
    xs, curves, limit, oom = data
    for i, (name, values) in enumerate(curves.items()):
        color = COLORS[i % len(COLORS)]
        ax.plot(xs, values, marker="o", linewidth=1.8, label=name, color=color)
        if oom.get(name):
            ax.scatter(oom[name], np.full(len(oom[name]), limit), marker="x", s=48, color=color,
                       zorder=4, label=f"{name} OOM")
    if limit is not None:
        ax.axhline(limit, color="#707981", ls=":", label=f"GPU capacity ({limit:g} GiB)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [tick_context(x) for x in xs], rotation=20 if len(xs) > 7 else 0)
    ax.set(title="Peak GPU memory vs. context", xlabel="Context (tokens)", ylabel="Peak VRAM (GiB)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="best", fontsize=8)


def plot_niah(ax, data):
    xs, depths, values, oom = data
    ax.grid(False)
    cmap = plt.colormaps["viridis"].with_extremes(bad="#e3e7eb")
    im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=1,
                   aspect="auto", origin="upper", interpolation="nearest")
    ax.figure.colorbar(im, ax=ax, label="Exact match", format=PercentFormatter(1))
    for (row, col), value in np.ndenumerate(values):
        if np.isnan(value):
            txt = "OOM" if (depths[row], xs[col]) in oom else "N/M"
            color = "#263847"
        else:
            txt = f"{value:.0%}"
            color = "white" if value < .52 else "#151b20"
        if values.size <= 100 or np.isnan(value):
            ax.text(col, row, txt, ha="center", va="center", color=color, fontsize=8)
    ax.set_xticks(range(len(xs)), [tick_context(x) for x in xs])
    ax.set_yticks(range(len(depths)), [f"{i:g}%" for i in depths])
    ax.set(title="Needle-in-a-Haystack", xlabel="Context (tokens)", ylabel="Needle depth")


def plot_ablation(ax, data):
    names, series_map = data
    if all(np.isnan(values).all() for values in series_map.values()):
        ax.set(title="Controlled RH / tool ablation")
        ax.text(.5, .5, "Not measured: no matched comparison", transform=ax.transAxes,
                ha="center", color="#475466")
        ax.set_xticks([])
        ax.set_yticks([])
        return
    positions = np.arange(len(names))
    width = .82 / len(series_map)
    for i, (name, values) in enumerate(series_map.items()):
        x = positions + (i - (len(series_map) - 1) / 2) * width
        ax.bar(x, values, width=width, label=name, color=COLORS[i % len(COLORS)])
        for loc in x[np.isnan(values)]:
            ax.text(loc, 1.25, "N/M", ha="center", rotation=90, fontsize=7, color="#475466")
    ax.set_xticks(positions, names)
    ax.set_ylim(0, 110)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.xaxis.grid(False)
    ax.set(title="Controlled RH / tool ablation", ylabel="Task score")
    ax.legend(loc="upper center", ncols=min(2, len(series_map)), fontsize=8)


def plot_gates(axes, data):
    left, right = axes
    horizons, alpha, bias_only = data
    left.set(title="Mamba-2 decay", xlabel="Bias-only half-life (tokens)" if bias_only else "Effective horizon (tokens)",
             ylabel="Head count")
    if horizons is not None:
        minimum, maximum = horizons.min(), horizons.max()
        if minimum == maximum:
            minimum, maximum = minimum * .8, maximum * 1.2
        left.hist(horizons, bins=np.geomspace(minimum, maximum, 25), color=COLORS[0])
        left.set_xscale("log")
    else:
        left.text(.5, .5, "Not measured", transform=left.transAxes, ha="center", color="#475466")
    right.set(xlim=(0, 1), title="Riemann spectral gates", xlabel=r"Gate $\alpha_h$", ylabel="Head count")
    if alpha is None:
        right.text(.5, .5, "Not measured", transform=right.transAxes, ha="center", color="#475466")
    else:
        right.hist(alpha, bins=np.linspace(0, 1, 21), color=COLORS[2])
        right.text(.98, .97, f"Exactly zero: {np.count_nonzero(alpha == 0)} / {len(alpha)}",
                   transform=right.transAxes, ha="right", va="top", color="#243447", fontsize=9)
    for ax in axes:
        ax.xaxis.grid(False)


def save_figure(fig, out, *, demo, mode_note):
    if demo:
        fig.suptitle(DEMO, fontsize=13, color="#b44b36", fontweight="bold")
    else:
        fig.supxlabel(mode_note, fontsize=8, color="#596979")
    fig.savefig(out, dpi=DPI, facecolor="white", metadata={"Description": DEMO if demo else mode_note})
    plt.close(fig)


def render(data, out, demo, provenance, *, mode_note=None):
    setup_style()
    out.mkdir(parents=True, exist_ok=True)
    titles = (plot_vram, plot_niah, plot_ablation)
    suffix = "_demo" if demo else ""
    filenames = [f"{name}{suffix}.png" for name in NAMES]
    mode_note = mode_note or "Provided benchmark JSON • missing values are not measured • see input manifest"
    for f, dataset, name in zip(titles, data[:3], filenames[:3]):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        f(ax, dataset)
        save_figure(fig, out / name, demo=demo, mode_note=mode_note)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    plot_gates(axes, data[3])
    save_figure(fig, out / filenames[3], demo=demo, mode_note=mode_note)
    fig = plt.figure(figsize=(16, 10), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    for i, f in enumerate(titles):
        f(fig.add_subplot(grid[i // 2, i % 2]), data[i])
    gates = grid[1, 1].subgridspec(1, 2)
    plot_gates([fig.add_subplot(gates[0, 0]), fig.add_subplot(gates[0, 1])], data[3])
    save_figure(fig, out / filenames[-1], demo=demo, mode_note=mode_note)
    what = "synthetic_demo" if demo else "supplied_json_not_independently_verified"
    (out / f"plot_manifest{suffix}.json").write_text(json.dumps(
        {"source": what, "dpi": DPI, "inputs": provenance, "figures": filenames},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return filenames


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("vram", "niah", "ablation", "gates"):
        p.add_argument(f"--{key}-json", f"--{key}_json", type=Path)
    p.add_argument("--out-dir", "--out_dir", type=Path)
    p.add_argument("--demo", action="store_true", help="Draw watermarked synthetic examples only")
    a = p.parse_args(argv)
    paths = {key: getattr(a, f"{key}_json") for key in ("vram", "niah", "ablation", "gates")}
    if a.demo and any(paths.values()):
        p.error("--demo cannot be mixed with JSON inputs")
    if not a.demo and not all(paths.values()):
        p.error("supply all four JSON inputs, or explicitly use --demo")
    raw, sources = {}, {}
    try:
        if a.demo:
            raw = demo_data()
        else:
            for key, path in paths.items():
                payload = path.read_bytes()
                record = json.loads(payload)
                if not isinstance(record, dict):
                    raise ValueError(f"{path}: expected a JSON object")
                if record.get("demo") is True or record.get("mode") in {"demo", "smoke", "mock"}:
                    raise ValueError(f"{path}: demo/smoke/mock input is not a measurement")
                raw[key] = record
                sources[key] = {"file": path.name, "sha256": sha256(payload).hexdigest()}
        validated = validate(raw)
    except (OSError, KeyError, TypeError, ValueError) as e:
        p.error(str(e))
    out = a.out_dir or Path("docs/benchmarks/demo" if a.demo else "docs/benchmarks/v040")
    for filename in render(validated, out, a.demo, sources):
        print(out / filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
