"""Build a public aggregate from the six original v0.3.9 pilot JSONs, offline."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.bench_niah_1m import cases, recall_gate, summarize
from scripts.qwen3_to_viesi.post_train_measure_viesi import exact
from scripts.qwen3_to_viesi.recall_probe import _score, output_diagnostics


def aggregate(root):
    fingerprints = {}

    def read(stem):
        name = f"v039_{stem}.json"
        data = (root / name).read_bytes()
        fingerprints[name] = sha256(data).hexdigest()
        return json.loads(data)

    def smoke(suffix):
        run = read("step10_h100_" + suffix)
        rows = run["rows"]
        plan = list(cases(run["lengths"], run["depths"], run["trials"], run["seed"]))
        cells = [(r["context_tokens"], r["depth_pct"], r["trial"], r["seed"]) for r in rows]
        if (run["state"] != "finished" or run["checkpoint"]["step"] != 10
                or "H100" not in run["gpu"] or run["dtype"] != "bfloat16"
                or run["chunk_size"] != 8192 or run["max_new_tokens"] != 12
                or run["model_settings"]["global_kv_dtype"] != "native"
                or run["model_settings"]["long_context_rope"] is not (suffix == "rope_on")
                or cells != plan or summarize(rows) != run["summary"]
                or any(r["status"] != "measured" or exact(r["response"], r["target"]) != r["exact_match"]
                       for r in rows)):
            raise ValueError(f"Inconsistent step-10 evidence in {suffix}")
        return run

    short, extended, off, on = map(smoke, ("short", "extended", "rope_off", "rope_on"))
    if any(r["checkpoint"] != short["checkpoint"] for r in (extended, off, on)):
        raise ValueError("Step-10 runs reference different checkpoints")
    keys = ("context_tokens", "depth_pct", "trial", "seed", "target", "needle_offset_tokens")
    if [[r[k] for k in keys] for r in off["rows"]] != [[r[k] for k in keys] for r in on["rows"]]:
        raise ValueError("Holdout probes are not paired")
    rows = short["rows"] + extended["rows"]
    longest = max(rows, key=lambda r: r["context_tokens"])
    telemetry = read("needle_4k_step100_pilot_summary")
    evidence = read("needle_4k_step100_probe")
    probe = evidence["probe"]
    accuracy = _score(probe)
    final = telemetry["sampled_steps"][-1]
    if (telemetry["steps"] != 100 or telemetry["checkpoint_step"] != 100 or final["step"] != 100
            or evidence["checkpoint"]["step"] != 100 or final["seq_len"] != probe["context_tokens"]
            or telemetry["probe_summary"] != [
                {"step": 100, "probe_4k_accuracy": accuracy, "total": len(probe["rows"])}]
            or [x["probe_raw"] for x in telemetry["raw_probe"]] != probe["rows"][::4]):
        raise ValueError("Step-100 training and probe logs disagree")
    replies = Counter(r["raw_output"].strip() for r in probe["rows"])
    return {
        "source_sha256": fingerprints,
        "step_10": {
            "gpu": short["gpu"], "dtype": short["dtype"], "chunk_size": short["chunk_size"],
            "unscaled": summarize(rows),
            "by_length": {str(n): summarize([r for r in rows if r["context_tokens"] == n])
                          for n in sorted({r["context_tokens"] for r in rows})},
            "longest_prompt": {k: longest[k] for k in (
                "context_tokens", "depth_pct", "generated_tokens", "prefill_seconds",
                "peak_allocated_gib", "peak_reserved_gib", "decode_steps", "decode_tok_s", "exact_match")},
            "paired_holdout": {mode: {**summarize(run["rows"]), "accepted": recall_gate(run["rows"])["accepted"]}
                               for mode, run in (("rope_off", off), ("rope_on", on))},
        },
        "step_100": {
            "tokens": final["tokens"], "seq_len": final["seq_len"], "loss": final["loss"],
            "grad_norm_before_clip": final["grad_norm_before_clip"],
            "peak_allocated_gib": max(r["peak_allocated_gib"] for r in telemetry["sampled_steps"]),
            "median_tok_s_after_warmup": telemetry["median_tok_s_after_warmup"],
            "checkpoint": telemetry["checkpoint_logs"][-1],
            "inline": {"schema": probe["schema"], "total": len(probe["rows"]),
                       "passed": sum(r["exact_match"] for r in probe["rows"]),
                       "depth_counts": dict(Counter(str(r["depth_pct"]) for r in probe["rows"])),
                       **output_diagnostics(probe["rows"]),
                       "modal_seven_digits": next((s for s, _ in replies.most_common(1)
                                                   if len(s) == 7 and s.isascii() and s.isdigit()), None)},
            "longer_context_tested": False,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()
    print(json.dumps(aggregate(args.source), indent=2))
