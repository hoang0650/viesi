"""Frozen CPU-only scaling check for a tiny model. No checkpoint, network or gate writer."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch

from benchmarks import bench_mla_binding as binding
from benchmarks import bench_mla_retrieval as base
from benchmarks.mla_four_records import LENGTHS, TRIALS, four_record_case

PRIOR = dict(binding.PRIOR, min_matches=2)
CONTINUATION = dict(PRIOR, continuation_gain=6.)


@torch.inference_mode()
def cache_parity(net, length):
    """Compare the last two logits with an odd chunk boundary and a final cached step."""
    _, _, _, seed = next(base.cases((length,), (50,), 1, base.RECALL_SEED))
    ids, _, _ = base.holdout_passkey(base.Bytes(), length, 50, seed)
    x = torch.tensor([ids])
    reference = net.prefill(x, chunk_size=8192, num_logits_to_keep=2).logits
    partial = net.prefill(x[:, :-1], chunk_size=997, num_logits_to_keep=1)
    last = net.decode_one_token(x[:, -1:], partial.cache)
    alternate = torch.cat((partial.logits, last.logits), dim=1)
    torch.testing.assert_close(reference, alternate, rtol=1e-4, atol=1e-4)
    return dict(max_abs_error=(reference - alternate).abs().max().item(),
                same_argmax=torch.equal(reference.argmax(-1), alternate.argmax(-1)))


def evaluate(net, seen, length, make_case=four_record_case):
    timings = dict(prefill=[], decode=[])
    single = {str(d): 0 for d in base.RECALL_DEPTHS}
    by_position = [0] * 4
    grouped = 0
    tested_values = set()
    tok = base.Bytes()

    def query(ids, value):
        if len(ids) != length:
            raise ValueError("Incorrect prompt length")
        tested_values.add(value)
        output = tok.decode(base.greedy(net, ids, timings))
        return base.exact(output, value)

    for n, depth, _, seed in base.cases((length,), base.RECALL_DEPTHS, base.RECALL_TRIALS, base.RECALL_SEED):
        ids, value, _ = base.holdout_passkey(tok, n, depth, seed)
        single[str(depth)] += query(ids, value)
    for trial in range(TRIALS):
        prompts, targets = make_case(length, trial)
        if len(prompts) != 4 or len(set(targets)) != 4:
            raise ValueError("Expected four distinct records")
        # Position here means order of appearance, independent of query order.
        responses = [query(ids, value) for ids, value in zip(prompts, targets, strict=True)]
        raw = bytes(prompts[0])
        order = sorted(range(4), key=lambda i: raw.index(targets[i].encode()))
        for rank, i in enumerate(order):
            by_position[rank] += responses[i]
        grouped += all(responses)
    return dict(context_tokens=length, prompts=len(timings["prefill"]),
                single_correct=sum(single.values()), single_by_depth=single,
                four_record_correct=sum(by_position), correct_by_record_order=by_position,
                all_four_correct=grouped, seen_test_values=len(seen.intersection(tested_values)),
                cache_bytes=timings["cache_bytes"],
                median_prefill_ms=round(1000 * median(timings["prefill"][1:]), 3),
                median_cached_step_ms=round(1000 * median(timings["decode"]), 3) if timings["decode"] else None)


def confirm_continuation(net, seen):
    """Compare the same weights on unseen questions before rechecking earlier controls."""
    from benchmarks.mla_binding_confirmation import binding_case
    from benchmarks.mla_four_confirmation import four_record_case as confirmation

    net.configure_ngram_memory(**PRIOR)
    before = evaluate(net, seen, 4096, confirmation)
    net.configure_ngram_memory(**CONTINUATION)
    after = evaluate(net, seen, 4096, confirmation)
    return dict(before=before, after=after, single=base.evaluate(net, seen),
                receipts=base.challenge(net, seen),
                two_record_confirmation=binding.binding_scores(net, seen, binding_case))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[73, 101])
    parser.add_argument("--lengths", type=int, choices=LENGTHS, nargs="+", default=LENGTHS)
    parser.add_argument("--continuation", action="store_true",
                        help="Test the fixed continuation bias and run paired 4K confirmation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    base.reset_ssm_backend_cache()
    torch.set_num_threads(1)
    results = dict(schema="viesi-tiny-4record-v1", checkpoint_gate_eligible=False, device="cpu",
                   torch=str(torch.__version__), dtype="float32", threads=1, tokenizer="UTF-8 bytes plus EOS",
                   training="varied-passkey 500 steps plus 200 single-record updates",
                   train_tokens=716800, prior=PRIOR, single_trials=len(base.RECALL_DEPTHS) * base.RECALL_TRIALS,
                   four_record_trials=TRIALS,
                   queries_per_four_record_trial=4, max_new_tokens=12, runs=[])
    if args.continuation:
        results.update(schema="viesi-tiny-continuation-v1", prior=CONTINUATION,
                       comparison_prior=PRIOR, confirmation=[])
    for seed in args.seeds:
        initial, seen, warmup = base.train("aligned", seed, 500, "varied-passkey")
        net, seen, _ = binding.continue_training(initial, seen, False, 200)
        if args.continuation:
            check = dict(seed=seed, **confirm_continuation(net, seen))
            results["confirmation"].append(check)
            print(json.dumps(check), flush=True)
        net.configure_ngram_memory(**results["prior"])
        for length in args.lengths:
            row = dict(seed=seed, parameters=warmup["parameters"], chunk_size=net.config.prefill_chunk_size,
                       cache_parity=cache_parity(net, length),
                       **evaluate(net, seen, length))
            results["runs"].append(row)
            print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
