"""Bounded post-training measurements from the actual committed 36-layer checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import signal
import time

import torch
from scripts.qwen3_to_viesi.sanity_eval_viesi import load_checkpoint, write_report
from viesi.model.mamba2_block import bias_half_lives

LENGTHS = (512, 2048, 8192, 32768, 131072, 262144, 524288, 1048576)
NIAH_LENGTHS = (4096, 32768, 131072)
DEPTHS = (10, 50, 90)
FILLERS = (
    "The library records desk archives meeting dates in chronological order.",
    "Monthly transit maps describe bus routes and accessible stations.",
    "Published weather notes mention clouds, wind and regional rainfall.",
    "The maintenance checklist includes lights, clocks and clean shelves.",
    "A cookbook describes several ways to prepare seasonal vegetables.",
    "The garden club meets at the public park and shares plant labels.",
    "Students checked the bibliography and revised their draft outline.",
    "The trail guide explains distances and includes a visitor information page.",
)


def compose(tok, length, depth, seed):
    rng = random.Random(seed)
    needle = str(rng.randrange(1000000, 10000000))
    enc = lambda text: tok.encode(text, add_special_tokens=False)
    start = enc("Read this archive. One record has the secret access code.\n")
    record = enc(f"\nThe secret access code is {needle}.\n")
    end = enc("\nQuestion: What is the secret access code? Output only its seven digits.\nAnswer: ")
    target = length - len(start) - len(record) - len(end)
    if target <= 0:
        raise ValueError("Context too short for the probe")
    texts = [enc(FILLERS[i] + "\n") for i in range(len(FILLERS))]
    if not all(texts):
        raise ValueError("Empty distractor encoding")
    pad = []
    while len(pad) < target:
        pad.extend(rng.choice(texts))
    pad = pad[:target]
    pos = round(target * depth / 100)
    return start + pad[:pos] + record + pad[pos:] + end, needle, len(start) + pos


def exact(answer, needle):
    return re.fullmatch(r"\s*" + re.escape(needle) + r"\s*", answer) is not None


class CellTimeout(Exception):
    pass


def timed_out(signum, frame):
    raise CellTimeout("Exceeded the wall-clock limit for this context")


@torch.inference_mode()
def measure(model, ids, device, *, tok=None, needle=None):
    x = torch.tensor([ids], device=device, dtype=torch.long)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    o = model.prefill(x, num_logits_to_keep=1)
    torch.cuda.synchronize(device)
    if not torch.isfinite(o.logits).all().item():
        raise FloatingPointError("Nonfinite prefill logits")
    prefill_seconds = time.perf_counter() - begin
    prefill_peak = torch.cuda.max_memory_allocated(device) / 2**30
    row = {"prefill_seconds": prefill_seconds, "peak_vram_gib": prefill_peak}
    if needle is not None:
        eos = {tok.eos_token_id, tok.get_vocab().get("<|im_end|>")}
        completion = []
        for _ in range(12):
            if not torch.isfinite(o.logits).all().item():
                raise FloatingPointError("Nonfinite decode logits")
            new = o.logits[:, -1].argmax(-1, keepdim=True)
            next_id = int(new.item())
            if next_id in eos:
                break
            completion.append(next_id)
            if len(completion) < 12:
                o = model.decode_one_token(new, o.cache)
        raw = tok.decode(completion, skip_special_tokens=False)
        row.update(response=raw, target=needle, exact_match=exact(raw, needle))
    return row


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("vram", "niah"), required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--config-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--end-unix", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    signal.signal(signal.SIGALRM, timed_out)
    device = torch.device(a.device)
    tokenizer = AutoTokenizer.from_pretrained(a.config_dir, local_files_only=True, trust_remote_code=False)
    model, ckpt, weights = load_checkpoint(a.checkpoint_dir, a.config_dir, device, torch.bfloat16)
    if weights["non_finite"]:
        raise FloatingPointError("Nonfinite checkpoint")
    props = torch.cuda.get_device_properties(device)
    # Exclude one-time kernel compilation/warmup from the actual cases.
    warm = tokenizer.encode(FILLERS[0], add_special_tokens=False)
    measure(model, warm, device)
    free_horizons = []
    for block in model.layers:
        core = block["hybrid"].core
        if hasattr(core, "A_log") and hasattr(core, "dt_bias"):
            rotary = getattr(core, "complex_state_kind", None) is not None
            half = bias_half_lives(core.A_log, core.dt_bias, complex_state=rotary)
            for val in half.detach().cpu().tolist():
                if math.isfinite(val) and val > 0:
                    free_horizons.append(val)
    report = {"kind": a.kind, "source": "measured_on_final_checkpoint", "checkpoint": ckpt,
              "gpu": props.name, "gpu_limit_gib": props.total_memory / 2**30, "dtype": "bfloat16",
              "rows": [], "batch": 1, "prefill_chunk_size": model.config.prefill_chunk_size,
              "memory_metric": "torch.cuda.max_memory_allocated; includes bf16 model and cache; excludes CUDA allocator reservation",
              "rh": {"status": "not_measured", "reason": "No matched trained RH or RH+tools checkpoints."},
              "gates": {"mamba_bias_only_half_life_tokens": free_horizons,
                        "horizon_assumption": "dt raw input = 0; not the effective task memory horizon",
                        "alpha_h_status": "not_applicable_rh_disabled"},
              "state": "running"}
    rows = report["rows"]
    if a.kind == "vram":
        cases = [(length, None, limit) for length, limit in zip(LENGTHS, (70, 80, 100, 170, 530, 640, 800, 1400))]
    else:
        cases = [(length, depth, 600 if length == 131072 else 175)
                 for length in NIAH_LENGTHS for depth in DEPTHS]
        # Prioritize one exact 128K trial before filling the rest of the matrix.
        cases.insert(2, cases.pop(7))
    pad = tokenizer.encode("\n".join(FILLERS), add_special_tokens=False)
    write_report(a.output, report)
    for index, (length, depth, limit) in enumerate(cases):
        remaining = a.end_unix - int(time.time()) - 15
        row = {"context_tokens": length, "depth_pct": depth,
               "status": "not_run_deadline" if remaining < 30 else "running"}
        rows.append(row)
        write_report(a.output, report)
        if remaining < 30:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        deadline = min(limit, remaining)
        if a.kind == "vram" and length == 524288:
            deadline = min(deadline, max(25, remaining - 120))
        row["time_limit_seconds"] = deadline
        try:
            if depth is None:
                ids = (pad * ((length + len(pad) - 1) // len(pad)))[:length]
                needle = None
            else:
                ids, needle, offset = compose(tokenizer, length, depth, seed=180000 + length * 101 + depth)
                row["needle_offset_tokens"] = offset
            signal.alarm(deadline)
            row.update(measure(model, ids, device, tok=tokenizer, needle=needle), status="measured")
        except (torch.cuda.OutOfMemoryError, CellTimeout, RuntimeError, FloatingPointError) as exc:
            reason = ("oom" if isinstance(exc, torch.cuda.OutOfMemoryError)
                      else "timeout" if isinstance(exc, CellTimeout) else "error")
            row.update(status=reason, error=str(exc)[:480])
        finally:
            signal.alarm(0)
        write_report(a.output, report)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report["state"] = "finished"
    write_report(a.output, report)


if __name__ == "__main__":
    main()
