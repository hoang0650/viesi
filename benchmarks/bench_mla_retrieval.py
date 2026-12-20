"""Offline CPU diagnostic for supervised Global MLA retrieval. Never issues DCP gate evidence."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import string
from time import perf_counter

import torch

from benchmarks.bench_niah_1m import RECALL_DEPTHS, RECALL_SEED, RECALL_TRIALS, cases, holdout_passkey
from benchmarks.bench_retrieval_controls import tensor_bytes
from scripts.llama3_to_viesi.common import make_config
from scripts.llama3_to_viesi.distill import StageModel, distillation_loss
from scripts.qwen3_to_viesi.distill_e2e import micro_batches
from scripts.qwen3_to_viesi.needle_data import format_needle
from scripts.qwen3_to_viesi.recall_probe import PROBE_LENGTH, compose, exact, run_probe, scenarios
from viesi import ViesiModel
from viesi.model.mamba2_block import reset_ssm_backend_cache

BATCH, LENGTH = 16, 64
RECIPES = {"short": (BATCH, LENGTH), "stage2-passkey": (8, 128), "varied-passkey": (8, 128)}
# Same initial tensors, CE, batches and optimizer. Only content heads and their loss vary.
VARIANTS = {"baseline": (0, 1., 0.), "aligned": (1, 1., .35), "focused": (1, 1.5, .35)}


class Bytes:
    """One token per UTF-8 byte plus EOS. No text normalization or answer filtering."""
    eos_token_id = 256
    vocab_size = 257

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def get_vocab(self):
        return {"<eos>": 256}

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode(errors="replace")


def examples(rng, batch=BATCH, length=LENGTH):
    """Short random ASCII distractors, one numeric record, unseen test wording."""
    records = ("\nLocker number ", "\nSafe combination ", "\nAccess ID ", "\nTag ")
    questions = ("\nReturn ID:", "\nResponse:", "\nDigits:", "\nReply:")
    alphabet = string.ascii_letters + "    ,?!.\n: "
    rows, starts = [], []
    for _ in range(batch):
        code = str(rng.randrange(1000000, 10000000))
        prefix = rng.choice(records)
        question = rng.choice(questions) + rng.choice(("", " "))
        fact = prefix + code + ".\n"
        filler = "".join(rng.choices(alphabet, k=length - 8 - len(fact) - len(question)))
        pos = rng.randrange(len(filler) + 1)
        text = filler[:pos] + fact + filler[pos:] + question + code
        rows.append(list(text.encode()) + [Bytes.eos_token_id])
        starts.append(pos + len(prefix))
    ids = torch.tensor(rows)
    labels = ids.clone()
    labels[:, :-8] = -100
    src = torch.tensor(starts)[:, None] + torch.arange(7)
    dst = torch.arange(length - 8, length - 1).expand_as(src)
    return ids, labels, torch.stack((dst, src), dim=-1)


def build(variant, seed, vocab_size=257):
    torch.manual_seed(seed)
    cfg = make_config(vocab_size, 48, 2, 96, 2, 24, 2, (1,), True)
    cfg.ssm_d_conv, cfg.ssm_d_state = 12, 8
    cfg.global_retrieval_heads, cfg.global_retrieval_scale, _ = VARIANTS[variant]
    return ViesiModel(cfg)


def stage2_examples(rng, varied=False, tokenizer=None):
    """Use the production passkey formatter and weighted query, space, digits and EOS."""
    batch, length = RECIPES["stage2-passkey"]
    alphabet = string.ascii_letters + "    ,?!.\n: "
    tok = tokenizer if tokenizer is not None else Bytes()
    # Sample single-token filler units so BPE merges cannot shorten a training block.
    units = [tok.encode(c) for c in alphabet]
    if any(len(unit) != 1 for unit in units):
        raise ValueError("Expected single-token filler units")
    alphabet_ids = [unit[0] for unit in units]
    rows = (format_needle(tok, rng.choices(alphabet_ids, k=length),
                          "passkey", rng, align=True, varied_passkeys=varied) for _ in range(batch))
    return next(micro_batches(rows, batch))


def train(variant, seed, steps, recipe="short", *, tokenizer=None, initial=None, data_seed=401, lr=.003):
    rng = random.Random(data_seed)
    tok = tokenizer if tokenizer is not None else Bytes()
    if tokenizer is not None and recipe == "short":
        raise ValueError("Short random ASCII examples require byte tokens")
    model = (initial if initial is not None else build(variant, seed, tok.vocab_size)).train()
    student = StageModel(model, checkpoint_layers=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    weight = VARIANTS[variant][2]
    batch, length = RECIPES[recipe]
    times, seen = [], set()
    for _ in range(steps):
        if recipe != "short":
            ids, labels, weights, pairs = stage2_examples(rng, varied=recipe == "varied-passkey", tokenizer=tok)
        else:
            ids, labels, pairs = examples(rng)
            weights = None
        seen.update(tok.decode(row) for row in ids[:, -8:-1].tolist())
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = distillation_loss(student, None, ids, labels, "end2end", alpha=1., sparse=True,
                                 chunk=batch * length, token_weights=weights,
                                 retrieval=pairs if weight else None,
                                 retrieval_weight=weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        times.append(perf_counter() - start)
    stats = dict(variant=variant, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                 train_tokens=steps * batch * length, last_loss=round(loss.item(), 6),
                 median_train_tok_s=round(batch * length / median(times[5:] or times)),
                 optimizer_state_bytes=tensor_bytes(dict(opt.state)))
    return model.eval(), seen, stats


@torch.inference_mode()
def greedy(model, ids, timings=None, *, eos_token_id=Bytes.eos_token_id):
    x = torch.tensor([ids])
    start = perf_counter()
    out = model.prefill(x, num_logits_to_keep=1)
    if timings is not None:
        timings["prefill"].append(perf_counter() - start)
        timings["cache_bytes"] = tensor_bytes(out.cache.hybrid)
    tokens = []
    for i in range(12):
        if not torch.isfinite(out.logits).all():
            raise FloatingPointError("Non-finite logits")
        t = out.logits[:, -1:].argmax(-1)
        if t.item() == eos_token_id:
            break
        tokens.append(t.item())
        if i < 11:
            start = perf_counter()
            out = model.decode_one_token(t, out.cache)
            if timings is not None:
                timings["decode"].append(perf_counter() - start)
    return tokens


def challenge_case(depth, trial):
    """Fresh filler and wording. Only a five-byte name changes between paired queries."""
    rng = random.Random(f"two-receipts-v1:{depth}:{trial}")
    a, b = map(str, rng.sample(range(1000000, 10000000), 2))
    lines = ("Morning deliveries arrive at the east loading platform.",
             "The crew sorts paper and glass into different boxes.",
             "The packing slip stays inside its cardboard sleeve.",
             "Couriers check the address before leaving the depot.")
    filler = "".join(rng.choice(lines) + "\n" for _ in range(100))
    first = f"\nReceipt for amber bears serial {a}.\n"
    second = f"\nReceipt for ivory bears serial {b}.\n"
    question = "\nTranscribe the serial from the amber receipt.\nSerial: "
    body = filler[:PROBE_LENGTH - len(question)]
    p = round((len(body) - len(first)) * depth / 100)
    q = round((len(body) - len(second)) * (0.7 if depth <= 50 else 0.3))
    single = body[:p] + first + body[p + len(first):]
    double = single[:q] + second + single[q + len(second):]
    prompts = (single + question, double + question, double + question.replace("amber", "ivory"))
    return [list(x.encode()) for x in prompts], (a, a, b)


def challenge(model, seen):
    counts = dict(single=0, amber=0, ivory=0, both=0, seen_test_values=0)
    for depth, trial, _ in scenarios():
        prompts, values = challenge_case(depth, trial)
        correct = [exact(Bytes().decode(greedy(model, ids)), value)
                   for ids, value in zip(prompts, values, strict=True)]
        for key, hit in zip(("single", "amber", "ivory"), correct, strict=True):
            counts[key] += hit
        counts["both"] += correct[1] and correct[2]
        counts["seen_test_values"] += len(seen.intersection(values))
    return counts


def evaluate(model, seen):
    tok = Bytes()
    timings = dict(prefill=[], decode=[])
    report = run_probe(tok, lambda ids: greedy(model, ids, timings), emit=None)
    scores = {key: [0, 0, 0] for key in ("inline", "changed", "both", "holdout")}
    overlap = 0
    for row, (depth, trial, seed) in zip(report["rows"], scenarios(), strict=True):
        ids, value, _ = compose(tok, PROBE_LENGTH, depth, seed)
        # Change every digit of the planted value, leaving all surrounding bytes identical.
        changed = str(1 + int(value[0]) % 9) + "".join(str((int(c) + 1) % 10) for c in value[1:])
        raw = bytes(ids)
        if raw.count(value.encode()) != 1:
            raise ValueError("Expected one planted value")
        modified = list(raw.replace(value.encode(), changed.encode()))
        alternate = exact(tok.decode(greedy(model, modified)), changed)
        overlap += int(value in seen) + int(changed in seen)
        i = RECALL_DEPTHS.index(depth)
        scores["inline"][i] += row["exact_match"]
        scores["changed"][i] += alternate
        scores["both"][i] += row["exact_match"] and alternate
    for length, depth, _, seed in cases((PROBE_LENGTH,), RECALL_DEPTHS, RECALL_TRIALS, RECALL_SEED):
        ids, value, _ = holdout_passkey(tok, length, depth, seed)
        overlap += int(value in seen)
        scores["holdout"][RECALL_DEPTHS.index(depth)] += exact(tok.decode(greedy(model, ids)), value)
    decode = timings["decode"]
    return dict(exact_by_depth=scores, exact_total={k: sum(v) for k, v in scores.items()},
                seen_test_values=overlap, cache_bytes=timings["cache_bytes"],
                median_prefill_ms=round(1000 * median(timings["prefill"][1:]), 3),
                median_cached_step_ms=round(1000 * median(decode), 3) if decode else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 29])
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--recipe", choices=RECIPES, default="short")
    p.add_argument("--challenge", action="store_true", help="Also test two records with a changed query")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("Expected a positive training budget")
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    reset_ssm_backend_cache()
    torch.set_num_threads(1)
    batch, length = RECIPES[args.recipe]
    results = dict(schema="viesi-tiny-byte-retrieval-v1", device="cpu", torch=str(torch.__version__),
                   dtype="float32", threads=1, recipe=args.recipe,
                   train_length=length, batch=batch, steps=args.steps,
                   eval_length=PROBE_LENGTH, depths=RECALL_DEPTHS, trials_per_depth=RECALL_TRIALS,
                   variants=VARIANTS, runs=[])
    for seed in args.seeds:
        for variant in args.variants:
            model, seen, stats = train(variant, seed, args.steps, args.recipe)
            stats.update(evaluate(model, seen))
            if args.challenge:
                stats["two_receipts_v1"] = challenge(model, seen)
            results["runs"].append(stats)
            print(json.dumps(stats), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
