"""Matched, unsharded CPU spectral trials. No 8B checkpoint or gate evidence."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch
from torch import nn

from .bench_retrieval_controls import tensor_bytes
from .spectral_cases import (ABSENT, DIGIT, EOS, LENGTHS, MAX_ANSWER, PROMPT, TASKS,
                             evaluation_cases, training_batch)
from scripts.llama3_to_viesi.common import make_config
from scripts.llama3_to_viesi.distill import optimizer_groups
from viesi import ViesiModel
from viesi.model.coprime_memory import benchmark_index
from viesi.model.mamba2_block import reset_ssm_backend_cache

VARIANTS = ("real", "rope_standard", "rope_random", "rope_zeta", "orthogonal", "gue",
            "complex_standard", "complex_zeta", "fixed", "contraction")
PAIRS = (VARIANTS[1:4], VARIANTS[4:6], ("real", *VARIANTS[6:8]), VARIANTS[8:])
BATCH = 15
WARMUP = 4


def build(name, interval):
    if name not in VARIANTS:
        raise ValueError(name)
    cfg = make_config(64, 32, 2, 64, 4, 16, 2, (1,), True)
    cfg.global_retrieval_heads = 2
    cfg.rms_norm_eps = 1e-6
    if name.startswith("rope_"):
        cfg.spectral_rope = name.split("_")[1]
    if name.startswith("complex_"):
        cfg.complex_ssm = name.split("_")[1]
    if name in ("gue", "orthogonal"):
        cfg.spectral_loss = name
        cfg.spectral_loss_interval = interval
    if name in ("fixed", "contraction"):
        cfg.use_recurrent_depth = True
        cfg.recurrent_depth.max_loops = 4
        cfg.recurrent_depth.enable_fixed_depth = name == "fixed"
        cfg.recurrent_depth.enable_contraction_exit = name == "contraction"
    return ViesiModel(cfg)


def analytical_flops(model, length, depth):
    """Ideal forward, one multiply-add counts as two. No padding or tile recompute."""
    cfg = model.config
    total = sum(2 * layer.weight.numel() for name, layer in model.named_modules()
                if isinstance(layer, nn.Linear) and not name.startswith("recurrent_depth"))
    d, h, n = cfg.hidden_dim, cfg.num_heads, cfg.ssm_d_state
    total += 14 * d**2 * depth
    total += 2 * cfg.ssm_d_conv * d + 5 * d * n + 3 * d + h
    if cfg.complex_ssm:
        total += 6.5 * h * n + h + 3 * d * n * math.ceil(length / 64) / length
    total += 4 * d * (length + 1) / 2
    if cfg.spectral_rope:
        total += cfg.spectral_rope_dim * (h * (length + 1) + 4 * h + 3)
    return round(total)


def effective_rank(model):
    w = model.layers[-1]["hybrid"].core.q_kv.weight[-model.config.latent_dim:].detach()
    s = torch.linalg.svdvals(w.float())
    p = s / s.sum().clamp_min(1e-12)
    return round(float((-torch.special.xlogy(p, p).sum()).exp()), 4)


@torch.inference_mode()
def generate(model, prompts):
    out = model.prefill(prompts)
    depth = float(out.avg_loops)
    result = []
    for i in range(MAX_ANSWER):
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        result.append(token)
        if i + 1 < MAX_ANSWER:
            out = model.decode_one_token(token, out.cache)
    return [tuple(row[:row.index(EOS)+1] if EOS in row else row)
            for row in torch.cat(result, dim=1).tolist()], depth


@torch.inference_mode()
def evaluate(model, length, samples):
    cases = evaluation_cases(length, samples)
    prompts = torch.tensor([c.prompt for c in cases])
    predictions, total_depth = [], 0.
    for batch in prompts.split(12):
        answers, depth = generate(model, batch)
        predictions.extend(answers)
        total_depth += depth * len(batch)
    depth = total_depth / len(cases)
    paired = list(zip(cases, predictions, strict=True))

    def metric(rows):
        rows = list(rows)
        return [sum(c.answer == p for c, p in rows), len(rows)]

    scores = {task: metric(row for row in paired if row[0].task == task) for task in TASKS}
    mqar = [c.answer == p for c, p in paired if c.task == "mqar"]
    scores["mqar_all_four"] = [sum(all(mqar[i:i+4]) for i in range(0, len(mqar), 4)), samples]
    answerable = [(c, p) for c, p in paired if c.task != "missing"]
    scores["by_digits"] = {str(n): metric(row for row in answerable if len(row[0].answer) == n+1)
                           for n in LENGTHS}
    scores["false_abstain"] = [sum(p[0] == ABSENT for _, p in answerable), len(answerable)]
    niah = [p for c, p in paired if c.task == "niah"]
    target = tuple(DIGIT + int(x) for x in "7999444")
    scores["7999444"] = [sum(p[:7] == target for p in niah), samples]
    scores["mode"] = [Counter(niah).most_common(1)[0][1], samples]
    scores["seven_digits"] = [sum(len(p) == 8 and p[-1] == EOS
                                  and all(DIGIT <= t < DIGIT+10 for t in p[:-1]) for p in niah), samples]
    prefill, decode = [], []
    for _ in range(6):
        start = perf_counter()
        out = model.prefill(prompts[:1])
        prefill.append(perf_counter() - start)
        cache = tensor_bytes(out.cache)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        start = perf_counter()
        model.decode_one_token(token, out.cache)
        decode.append(perf_counter() - start)
    return dict(length=length, scores=scores, cache_bytes_per_token=round(cache / length, 3),
                prefill_tok_s=round(length / median(prefill[1:])), decode_tok_s=round(1 / median(decode[1:])),
                depth=round(depth, 4),
                refinement_saved=round(1 - depth / model.config.recurrent_depth.max_loops, 4)
                if model.recurrent_depth is not None else 0.,
                flops_per_token=analytical_flops(model, length, depth))


def train(name, seed, steps, interval):
    torch.manual_seed(seed)
    model = build(name, interval)
    opt = torch.optim.AdamW(optimizer_groups(model, decay=.01), lr=.003, foreach=False)
    rng = Random(100000 + seed)
    elapsed, losses = [], []
    for step in range(1, steps+1):
        x, y = training_batch(rng, BATCH)
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(x, labels=y, optimizer_step=step)
        out.loss.backward()
        opt.step()
        if step > WARMUP:
            elapsed.append(perf_counter() - start)
        losses.append(out.loss.item())
    if not all(map(math.isfinite, losses)):
        raise ValueError(f"Nonfinite loss for {name}")
    model.eval()
    tokens = x.numel()
    rank = effective_rank(model)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tail = losses[-16:]
    info = dict(seed=seed, active_params=count, train_tokens=tokens * steps,
                train_tok_s=round(tokens * len(elapsed) / sum(elapsed)),
                loss=round(sum(tail) / len(tail), 5), effective_rank=rank,
                regularized_steps=steps // interval if model.config.spectral_loss else 0)
    return model, info


def run(name, seed, steps, interval, samples, memory_4k=False):
    model, info = train(name, seed, steps, interval)
    rows = []
    for reader in (("off", "unique", "latest") if name == "real" else ("off",)):
        if reader != "off":
            model.configure_ngram_memory(gain=16., order=2, window=10, copy_gain=12., latest=reader=="latest")
        lengths = [PROMPT, 4 * PROMPT, 8 * PROMPT]
        if memory_4k and name == "real":
            lengths.append(4096)
        rows.append(dict(**info, variant=name if reader == "off" else reader,
                         evaluations=[evaluate(model, length, samples) for length in lengths]))
    return rows


def markdown(data):
    lines = ["# Spectral CPU ablations", "",
             f"FP32 on one CPU thread, {data['steps']} updates per arm, batch {BATCH}, "
             f"{PROMPT}-token prompts plus {MAX_ANSWER-1} answer or padding positions. "
             f"Training throughput excludes data generation and the first {WARMUP} updates. "
             "Loss averages up to the last 16 training objectives. Rank uses singular-value entropy.",
             "", "The unique and latest readers reuse the trained real model. "
             "The spectral arms use neither reader. All scores below are symbolic. "
             "The 8B 4K gate remains untested by this trial.", "",
             "| Seed | Variant | Active params | Train tok/s | Loss | Rank | Regularized steps |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in data["rows"]:
        lines.append("| {seed} | {variant} | {active_params} | {train_tok_s} | {loss} | {effective_rank} | {regularized_steps} |".format(**row))
    lines.extend(["", "Ideal forward FLOPs count projections, causal attention pairs, convolution, "
                  "state arithmetic and active refinement. They exclude norms, nonlinearities, "
                  "indexing, tile recomputation, backward and auxiliary training costs. "
                  "The estimate assumes all prompt logits, even when prefill prunes rows. "
                  "Cache counts live tensor payload per prompt token. One warm-up then five "
                  "timed single-prompt trials use median prefill and one cached decode step.",
                  "", "| Seed | Variant | Length | FLOPs/tok | B/tok | Prefill tok/s | Decode tok/s | Depth | Refinement saved |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in data["rows"]:
        for ev in row["evaluations"]:
            lines.append("| {seed} | {variant} | {length} | {flops_per_token} | {cache_bytes_per_token} | {prefill_tok_s} | {decode_tok_s} | {depth} | {refinement_saved:.1%} |".format(**row, **ev))
    lines.extend(["", "Exact greedy answers include EOS. MQAR all requires four correct re-queries. "
                  "Missing counts correct abstentions. False abstain counts any initial abstention on a present key. "
                  "Mode is the most frequent output share on single-needle prompts.",
                  "", "| Seed | Variant | Length | NIAH | MQAR | All | Duplicate | Update | Missing | False abstain | 1 digit | 3 | 7 | 7999444 | Mode | 7-digit format |",
                  "|---|---|---:|" + "---:|" * 13])
    for row in data["rows"]:
        for ev in row["evaluations"]:
            s = ev["scores"]
            metrics = [s[k] for k in ("niah", "mqar", "mqar_all_four", "duplicate", "update", "missing", "false_abstain")]
            metrics += list(s["by_digits"].values()) + [s[k] for k in ("7999444", "mode", "seven_digits")]
            lines.append(f"| {row['seed']} | {row['variant']} | {ev['length']} | " +
                         " | ".join(f"{a}/{b}" for a, b in metrics) + " |")
    lines.extend(["", "Standalone sparse index, fixed tag and position storage. "
                  "Joint collisions count duplicate fingerprints over distinct keys. "
                  "Recall counts correct prior positions after intervening writes.",
                  "", "| Moduli | Bytes | Joint collisions | Slot collisions | Delayed recall | False hits | Steps/s |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for r in data["index"]:
        lines.append("| {moduli} | {cache_bytes} | {collisions} | {slot_collisions} | {recall_exact}/{recall_total} | {false_matches} | {tokens_per_second:.0f} |".format(**r))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--interval", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[73])
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--memory-4k", action="store_true", help="Also test symbolic reader controls at 4096")
    args = parser.parse_args(argv)
    if (args.steps <= WARMUP or not 0 < args.interval <= args.steps
            or args.samples < 3 or args.output.suffix != ".json"):
        parser.error("Require a JSON path, >4 steps, 1 <= interval <= steps and >=3 samples")
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    torch.set_num_threads(1)
    reset_ssm_backend_cache()
    rows = []
    for seed in args.seeds:
        for name in VARIANTS:
            rows.extend(run(name, seed, args.steps, args.interval, args.samples, args.memory_4k))
    for group in PAIRS:
        if len({(r["active_params"], r["train_tokens"]) for r in rows if r["variant"] in group}) != 1:
            raise RuntimeError(f"Unmatched parameters or training tokens for {group}")
    data = dict(device="cpu", precision="float32", torch=torch.__version__, threads=1, seeds=args.seeds,
                prompt_length=PROMPT, batch=BATCH, steps=args.steps, interval=args.interval,
                warmup=WARMUP, rows=rows, index=benchmark_index(seed=args.seeds[0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(data), encoding="utf-8")


if __name__ == "__main__":
    main()
