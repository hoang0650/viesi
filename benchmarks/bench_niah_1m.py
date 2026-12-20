"""Exact passkey recall and synchronized cached decoding on a local VIESI checkpoint."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import random
import time

import torch

from scripts.qwen3_to_viesi.post_train_measure_viesi import DEPTHS, FILLERS, compose, exact
from scripts.qwen3_to_viesi.sanity_eval_viesi import load_checkpoint, write_report

LENGTHS = (4096, 32768, 131072, 262144, 524288, 1048576)
RECALL_LENGTHS, RECALL_DEPTHS, RECALL_TRIALS, RECALL_SEED = (4096, 32768), (10, 50, 90), 4, 774853
GATE_DECODE_BUDGET = 12


def holdout_passkey(tok, length, depth, seed):
    """Disjoint wording and deterministic seeds; never used by the trainer."""
    rng = random.Random(f"recall-holdout-v1:{seed}")
    value = str(rng.randrange(1000000, 10000000))
    fact, query = rng.choice((
        ("\nArchive exhibit. Restoration key: {value}.\n",
         "\nWhat is the archive restoration key? Reply with seven digits only.\nAnswer:"),
        ("\nLab equipment dossier. Calibration reference: {value}.\n",
         "\nReturn only the seven-digit calibration reference.\nAnswer:"),
    ))
    enc = lambda text: tok.encode(text, add_special_tokens=False)
    record, suffix = enc(fact.format(value=value)), enc(query)
    fillers = [enc(line + "\n") for line in FILLERS]
    room = length - len(record) - len(suffix)
    if room <= 0 or not all(fillers):
        raise ValueError("Holdout prompt does not fit the context")
    pad = []
    while len(pad) < room:
        pad.extend(rng.choice(fillers))
    pos = round(room * depth / 100)
    return pad[:pos] + record + pad[pos:room] + suffix, value, pos


def recall_gate(rows):
    """Require at least 3/4 exact answers in EACH length/depth cell."""
    cells = []
    for length in RECALL_LENGTHS:
        for depth in RECALL_DEPTHS:
            group = [r for r in rows if (r["context_tokens"], r["depth_pct"]) == (length, depth)]
            measured = [r for r in group if r["status"] == "measured"]
            trials = {r["trial"] for r in measured}
            complete = len(group) == len(measured) == RECALL_TRIALS and trials == set(range(RECALL_TRIALS))
            passed = sum(r["exact_match"] is True for r in measured)
            cells.append({"context_tokens": length, "depth_pct": depth, "planned": RECALL_TRIALS,
                          "measured": len(measured), "passed": passed,
                          "accepted": complete and passed >= 3})
    return {"suite": "recall-holdout-v1", "cells": cells, "accepted": all(c["accepted"] for c in cells)}



def cases(lengths=LENGTHS, depths=DEPTHS, trials=1, seed=180000):
    for length in lengths:
        for depth in depths:
            for trial in range(trials):
                # Trial zero is comparable to the original v0.4.0 pilot.
                yield length, depth, trial, seed + length * 101 + depth + trial * 1_000_000_000


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_memory(device):
    if device.type != "cuda":
        return {"peak_allocated_gib": None, "peak_reserved_gib": None}
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}


@torch.inference_mode()
def measure(model, tokenizer, ids, target, device, *, max_new_tokens=12, chunk_size=None):
    """The first prediction comes from prefill. Time only subsequent cached steps."""
    x = torch.tensor([ids], device=device, dtype=torch.long)
    eos = {tokenizer.eos_token_id, tokenizer.get_vocab().get("<|im_end|>")}
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    out = model.prefill(x, chunk_size=chunk_size, num_logits_to_keep=1)
    _sync(device)
    prefill = time.perf_counter() - start
    prefill_memory = _peak_memory(device)
    if not torch.isfinite(out.logits).all().item():
        raise FloatingPointError("Nonfinite prefill logits")
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    first = token.item()
    completion = [] if first in eos else [first]
    steps = 0
    start = time.perf_counter()
    if completion:
        for _ in range(max_new_tokens - 1):
            out = model.decode_one_token(token, out.cache)
            steps += 1
            if not torch.isfinite(out.logits).all().item():
                raise FloatingPointError("Nonfinite decode logits")
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            token_id = token.item()
            if token_id in eos:
                break
            completion.append(token_id)
    _sync(device)
    elapsed = time.perf_counter() - start
    response = tokenizer.decode(completion, skip_special_tokens=False)
    return {
        "prefill_seconds": prefill,
        "prefill_peak_allocated_gib": prefill_memory["peak_allocated_gib"],
        "prefill_peak_reserved_gib": prefill_memory["peak_reserved_gib"],
        **_peak_memory(device),
        "decode_steps": steps,
        "decode_seconds": elapsed if steps else 0.0,
        "decode_tok_s": steps / elapsed if steps and elapsed > 0 else None,
        "response": response, "target": target, "exact_match": exact(response, target),
        "generated_tokens": len(completion),
    }


def summarize(rows):
    scored = [row for row in rows if row["status"] == "measured"]
    passed = sum(row["exact_match"] for row in scored)
    return {"attempted": len(rows), "measured": len(scored), "passed": passed,
            "errors": len(rows) - len(scored), "accuracy": passed / len(scored) if scored else None}


def summarize_contexts(rows, *, lengths, depths, trials):
    """Give observed test maxima, not an architecture limit or an extrapolation."""
    result = {}
    expected = {(d, i) for d in depths for i in range(trials)}
    for length in sorted(set(lengths)):
        group = [r for r in rows if r["context_tokens"] == length]
        counts = summarize(group)
        generated = sum(r.get("generated_tokens", 0) > 0 for r in group if r["status"] == "measured")
        observed_keys = {(r["depth_pct"], r["trial"]) for r in group}
        plan_complete = (bool(expected) and observed_keys == expected
                         and counts["measured"] == len(group) == len(expected))
        result[length] = {**counts, "planned": len(expected), "generated": generated,
                          "complete": plan_complete,
                          "all_exact": plan_complete and counts["passed"] == len(expected)}
    return {
        "per_length": result,
        "longest_prefill_and_decode_completed": max((l for l,r in result.items() if r["measured"]), default=None),
        "longest_nonempty_answer": max((l for l,r in result.items() if r["generated"]), default=None),
        "longest_any_exact": max((l for l,r in result.items() if r["passed"]), default=None),
        "longest_all_exact": max((l for l,r in result.items() if r["all_exact"]), default=None),
    }


def acceptance_1m(rows, *, depths, trials, max_prefill_seconds, device):
    """Require every planned 1M case to pass; errors are not a smaller denominator."""
    planned = {(depth, i) for depth in depths for i in range(trials)}
    million = [r for r in rows if r["context_tokens"] == 1048576]
    counts = summarize(million)
    keys = {(r["depth_pct"], r["trial"]) for r in million}
    latencies = [r["prefill_seconds"] for r in million if r["status"] == "measured"]
    max_prefill = max(latencies, default=None)
    complete = bool(planned) and keys == planned and counts["measured"] == len(million) == len(planned)
    accepted = (device.startswith("cuda") and complete and counts["passed"] == len(planned)
                and all(0 < t < max_prefill_seconds for t in latencies))
    return {**counts, "planned": len(planned), "complete": complete,
            "threshold_seconds": max_prefill_seconds, "slowest_prefill_seconds": max_prefill,
            "accepted": accepted}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--depths", type=int, nargs="+", default=DEPTHS)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=180000)
    parser.add_argument("--max-new-tokens", type=int, default=GATE_DECODE_BUDGET,
                        help="Greedy decode budget. Fixed holdouts and acceptance gates use 12.")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--global-kv-dtype", choices=("native", "fp8"))
    parser.add_argument("--long-context-rope", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--global-rope-theta", type=float)
    parser.add_argument("--yarn-factor", type=float)
    parser.add_argument("--require-1m-prefill-under", type=float, metavar="SECONDS",
                        help="Require all 1M trials to exact-match and finish under this per-case CUDA latency")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--recall-holdout-4k-32k", action="store_true",
                       help="Measure the fixed holdout without requiring its score threshold")
    suite.add_argument("--recall-gate-4k-32k", action="store_true",
                        help="Fixed 24-case disjoint holdout; override lengths, depths, trials and seed")
    args = parser.parse_args(argv)
    recall_suite = args.recall_gate_4k_32k or args.recall_holdout_4k_32k
    # Shorter decoding can turn a correct prefix followed by junk into a pass.
    if (recall_suite or args.require_1m_prefill_under is not None) and args.max_new_tokens != GATE_DECODE_BUDGET:
        parser.error(f"Fixed holdouts and acceptance gates require --max-new-tokens {GATE_DECODE_BUDGET}")
    if recall_suite:
        if (not args.device.startswith("cuda") or args.long_context_rope is None
                or args.require_1m_prefill_under is not None):
            parser.error("The fixed holdout requires CUDA, an explicit RoPE setting and no 1M gate")
        if args.recall_gate_4k_32k and not args.long_context_rope:
            parser.error("The candidate recall gate requires --long-context-rope")
        if args.global_kv_dtype not in (None, "native"):
            parser.error("The recall gate uses native KV, without FP8")
        args.global_kv_dtype = "native"
        args.lengths, args.depths = RECALL_LENGTHS, RECALL_DEPTHS
        args.trials, args.seed = RECALL_TRIALS, RECALL_SEED
    if (args.trials < 1 or args.max_new_tokens < 1 or min(args.lengths) < 1
            or not all(0 <= d <= 100 for d in args.depths)
            or (args.chunk_size is not None and args.chunk_size < 1)):
        parser.error("Use positive lengths, trials and chunk sizes and depth percentages in [0, 100]")
    if args.require_1m_prefill_under is not None:
        import math
        if (not math.isfinite(args.require_1m_prefill_under) or args.require_1m_prefill_under <= 0
                or 1048576 not in args.lengths or not args.device.startswith("cuda")
                or len(set(args.lengths)) != len(args.lengths) or len(set(args.depths)) != len(args.depths)):
            parser.error("The 1M gate needs CUDA, 1048576 tokens, positive finite threshold and unique cells")
    from transformers import AutoTokenizer

    config = args.config_dir or args.checkpoint_dir
    if not args.config_dir and not (config / "viesi_config.json").is_file() and config.name.startswith("step_"):
        config = config.parent
    tokenizer = AutoTokenizer.from_pretrained(config, local_files_only=True, trust_remote_code=False)
    device = torch.device(args.device)
    model, checkpoint, stats = load_checkpoint(args.checkpoint_dir, config, device, getattr(torch, args.dtype))
    if stats["non_finite"]:
        raise FloatingPointError("Nonfinite checkpoint weights")
    options = ("global_kv_dtype", "long_context_rope", "global_rope_theta", "yarn_factor")
    overrides = {name: getattr(args, name) for name in options if getattr(args, name) is not None}
    if overrides:
        model.configure_long_context(**overrides)
    report = {
        "checkpoint": checkpoint, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": args.dtype, "chunk_size": args.chunk_size or model.config.prefill_chunk_size,
        "model_settings": {name: getattr(model.config, name) for name in
                           (*options, "global_retrieval_heads", "global_retrieval_scale")},
        "lengths": args.lengths, "depths": args.depths, "trials": args.trials,
        "seed": args.seed, "max_new_tokens": args.max_new_tokens,
        "decode_metric": "end-to-end cached greedy steps incl. finite checks, host sync and terminal EOS; excludes first prefill prediction",
        "state": "running", "rows": [],
    }
    write_report(args.output, report)
    warmup = tokenizer.encode(FILLERS[0], add_special_tokens=False)
    measure(model, tokenizer, warmup, "", device, max_new_tokens=2, chunk_size=args.chunk_size)
    make_case = holdout_passkey if recall_suite else compose
    for length, depth, trial, seed in cases(args.lengths, args.depths, args.trials, args.seed):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ids, target, offset = make_case(tokenizer, length, depth, seed)
        row = {"context_tokens": len(ids), "depth_pct": depth, "trial": trial, "seed": seed,
               "needle_offset_tokens": offset, "status": "running"}
        report["rows"].append(row)
        write_report(args.output, report)
        try:
            row.update(measure(model, tokenizer, ids, target, device, chunk_size=args.chunk_size,
                               max_new_tokens=args.max_new_tokens), status="measured")
        except (RuntimeError, FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
            row.update(status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "error",
                       error=str(exc)[:480], **_peak_memory(device))
        report["summary"] = summarize(report["rows"])
        write_report(args.output, report)
    report["observed_context"] = summarize_contexts(
        report["rows"], lengths=args.lengths, depths=args.depths, trials=args.trials)
    if args.require_1m_prefill_under is not None:
        report["acceptance_1m"] = acceptance_1m(
            report["rows"], depths=args.depths, trials=args.trials, device=str(device),
            max_prefill_seconds=args.require_1m_prefill_under)
    if recall_suite:
        report["recall_gate"] = recall_gate(report["rows"])
    report["state"] = "finished"
    write_report(args.output, report)
    print(report["summary"])
    if "acceptance_1m" in report and not report["acceptance_1m"]["accepted"]:
        raise SystemExit("1M acceptance failed. See the complete per-cell report.")
    if args.recall_gate_4k_32k and not report["recall_gate"]["accepted"]:
        raise SystemExit("4K-32K recall gate failed. See each length/depth cell.")
    if report["summary"]["errors"]:
        raise SystemExit("Some cells failed. See the per-cell report.")


if __name__ == "__main__":
    main()
