"""Matched CPU-only two-record retrieval experiment. Never writes gate evidence."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
from statistics import median
import string
from time import perf_counter

import torch

from benchmarks import bench_mla_retrieval as base
from benchmarks.mla_binding_cases import binding_case
from scripts.llama3_to_viesi.distill import StageModel, distillation_loss
from scripts.qwen3_to_viesi.distill_e2e import micro_batches
from scripts.qwen3_to_viesi.needle_data import format_needle, format_paired_needles
from scripts.qwen3_to_viesi.recall_probe import exact, scenarios

BATCH, LENGTH, SEED = 8, 128, 1972
PRIOR = dict(order=4, window=36, gain=5.)


def examples(rng, paired):
    """Either eight single lookups or two matched pairs plus four single lookups."""
    rows = []
    alphabet = string.ascii_letters + "    ,?!.\n: "
    for i in range(6 if paired else 8):
        fill = list("".join(rng.choices(alphabet, k=LENGTH)).encode())
        if paired and i < 2:
            rows.extend(format_paired_needles(base.Bytes(), fill, rng, align=True))
        else:
            rows.append(format_needle(base.Bytes(), fill, "passkey", rng, align=True, varied_passkeys=True))
    return next(micro_batches(rows, BATCH))


def continue_training(initial, seen, paired, steps):
    # Identical initial tensors. Both arms start a new optimizer at the same LR.
    net = deepcopy(initial).train()
    seen = set(seen)
    student = StageModel(net, checkpoint_layers=False)
    opt = torch.optim.AdamW(net.parameters(), lr=.0005, foreach=False)
    rng = random.Random(SEED)
    durations = []
    for _ in range(steps):
        ids, labels, weights, pairs = examples(rng, paired)
        # Both directions of each pair occur in the batch. Include all values.
        seen.update(bytes(row).decode() for row in ids[:, -8:-1].tolist())
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = distillation_loss(student, None, ids, labels, "end2end", alpha=1., sparse=True,
                                 chunk=BATCH * LENGTH, token_weights=weights, retrieval=pairs,
                                 retrieval_weight=.35)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        durations.append(perf_counter() - start)
    return net.eval(), seen, dict(median_train_tok_s=round(BATCH * LENGTH / median(durations[5:] or durations)),
                                  last_loss=round(loss.item(), 6))


def binding_scores(net, seen, make_case=binding_case):
    """Every strict success requires both names to work with both assignments."""
    totals = dict(single=0, original_pairs=0, swapped_pairs=0, all_four=0, individual=0,
                  query_changed=0, seen_test_values=0)
    by_depth = {str(d): 0 for d in base.RECALL_DEPTHS}
    for depth, trial, _ in scenarios():
        prompts, targets = make_case(depth, trial)
        predictions = [base.Bytes().decode(base.greedy(net, ids)) for ids in prompts]
        correct = [exact(y, t) for y, t in zip(predictions, targets, strict=True)]
        totals["single"] += correct[0]
        totals["original_pairs"] += all(correct[1:3])
        totals["swapped_pairs"] += all(correct[3:])
        totals["all_four"] += all(correct[1:])
        totals["individual"] += sum(correct[1:])
        totals["query_changed"] += predictions[1] != predictions[2]
        totals["seen_test_values"] += len(seen.intersection(targets))
        by_depth[str(depth)] += all(correct[1:])
    return dict(**totals, all_four_by_depth=by_depth)


def evaluate(net, seen, enabled):
    net.configure_ngram_memory(**PRIOR if enabled else {})
    metrics = base.evaluate(net, seen)
    metrics["two_receipts_v1"] = base.challenge(net, seen)
    metrics["binding_v1"] = binding_scores(net, seen)
    return metrics


def confirm(net, seen):
    """Repeat the original tests at the fixed two-match threshold and compare on new prompts."""
    from benchmarks.mla_binding_confirmation import binding_case as confirmation

    checks = {}
    for minimum in (0, 1, 2):
        net.configure_ngram_memory(**dict(PRIOR, min_matches=minimum) if minimum else {})
        checks[str(minimum)] = binding_scores(net, seen, confirmation)
    metrics = base.evaluate(net, seen)
    metrics["two_receipts_v1"] = base.challenge(net, seen)
    metrics["binding_v1"] = binding_scores(net, seen)
    return dict(**metrics, confirmation_by_min_matches=checks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[73, 101])
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--confirm", action="store_true",
                   help="Use single-record training and compare off, one and two matches on new cases")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if min(args.steps, args.warmup_steps) < 1:
        p.error("Expected positive training budgets")
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    base.reset_ssm_backend_cache()
    torch.set_num_threads(1)
    results = dict(schema="viesi-tiny-binding-v1", checkpoint_gate_eligible=False, device="cpu",
                   torch=str(torch.__version__), dtype="float32", threads=1, tokenizer="UTF-8 bytes plus EOS",
                   train_length=LENGTH, batch=BATCH, warmup_steps=args.warmup_steps, steps=args.steps,
                   warmup_data_seed=401, continuation_data_seed=SEED, prior=PRIOR,
                   eval_length=base.PROBE_LENGTH, depths=base.RECALL_DEPTHS,
                   trials_per_depth=base.RECALL_TRIALS, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.confirm:
        results.update(schema="viesi-tiny-binding-confirmation-v1", prior=dict(PRIOR, min_matches=2))
    for seed in args.seeds:
        initial, seen, warmup = base.train("aligned", seed, args.warmup_steps, "varied-passkey")
        for paired in ((False,) if args.confirm else (False, True)):
            model, values, stats = continue_training(initial, seen, paired, args.steps)
            for enabled in ((True,) if args.confirm else (False, True)):
                scores = confirm(model, values) if args.confirm else evaluate(model, values, enabled)
                run = dict(seed=seed, paired=paired, prior=enabled, parameters=warmup["parameters"],
                           train_tokens=warmup["train_tokens"] + args.steps * BATCH * LENGTH,
                           **stats, **scores)
                results["runs"].append(run)
                print(json.dumps(run), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
