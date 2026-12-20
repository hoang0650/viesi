"""Small CPU model with pinned Qwen segmentation. No 8B weights or gate evidence."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch

from benchmarks import bench_mla_retrieval as base
from benchmarks import mla_subword_cases as cases
from benchmarks.bench_mla_scaling import CONTINUATION, TRIALS

UNIGRAM = dict(CONTINUATION, order=1, min_matches=1)
STRONG = dict(UNIGRAM, gain=8., continuation_gain=12.)
COPY = dict(STRONG, copy_gain=8.)


class CompactTokens:
    """One-to-one ID renumbering. Reserve the same output width before seeing any prompts."""
    vocab_size = 1024
    eos_token_id = 0

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.original = [tokenizer.token_to_id("<|im_end|>")]
        if self.original[0] is None:
            raise ValueError("Missing Qwen EOS")
        self.compact = {self.original[0]: self.eos_token_id}

    def remap(self, ids):
        indices = []
        for token in ids:
            if token not in self.compact:
                if len(self.original) >= self.vocab_size:
                    raise ValueError("Compact vocabulary exhausted")
                self.compact[token] = len(self.original)
                self.original.append(token)
            indices.append(self.compact[token])
        return indices

    def encode(self, text, add_special_tokens=False):
        return self.remap(self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids):
        # Unused output rows still compete in the full softmax. Count a win by one as a miss.
        if any(i < 0 or i >= len(self.original) for i in ids):
            return "\ufffd"
        return self.tokenizer.decode([self.original[i] for i in ids], skip_special_tokens=False)


def train(tok, seed):
    initial, seen, first = base.train("aligned", seed, 500, "varied-passkey", tokenizer=tok)
    net, later, last = base.train("aligned", seed, 200, "varied-passkey", tokenizer=tok,
                                  initial=initial, data_seed=1972, lr=.0005)
    return net, seen | later, dict(parameters=first["parameters"], train_ids=len(tok.original),
                                   train_tokens=first["train_tokens"] + last["train_tokens"],
                                   median_train_tok_s=[first["median_train_tok_s"], last["median_train_tok_s"]])


def prompts(tok, holdout=False):
    # Build the evaluation mapping only after both stages of training.
    groups = {}
    for similar, name in ((False, "theatre"), (True, "similar")):
        groups[name] = []
        for trial in range(TRIALS):
            rows, targets = cases.four_record_case(tok.tokenizer, trial, similar)
            groups[name].append(([tok.remap(ids) for ids in rows], targets))
    groups["inline"] = []
    for depth, _, seed in base.scenarios():
        row, value, _ = base.compose(tok, cases.LENGTH, depth, seed)
        groups["inline"].append(([row], [value]))
    if holdout:
        from benchmarks import mla_subword_holdout
        groups["library"] = []
        for trial in range(TRIALS):
            rows, targets = mla_subword_holdout.four_record_case(tok.tokenizer, trial)
            groups["library"].append(([tok.remap(ids) for ids in rows], targets))
    return groups


def evaluate(net, tok, groups, seen, options):
    net.configure_ngram_memory(**options)
    report = {}
    for name, trials in groups.items():
        timings = dict(prefill=[], decode=[])
        hits = []
        overlap = set()
        short = 0
        for rows, targets in trials:
            overlap.update(seen.intersection(targets))
            current = []
            for ids, target in zip(rows, targets, strict=True):
                if len(ids) != cases.LENGTH:
                    raise ValueError("Unexpected prompt length")
                out = base.greedy(net, ids, timings, eos_token_id=tok.eos_token_id)
                raw = tok.decode(out)
                current.append(base.exact(raw, target))
                short += raw.strip() == target[:-1] and len(out) < 12
            hits.append(current)
        report[name] = dict(exact=sum(map(sum, hits)), prompts=sum(map(len, hits)),
                            strict=sum(map(all, hits)), groups=len(hits), stopped_one_early=short,
                            seen_test_values=len(overlap), cache_bytes=timings["cache_bytes"],
                            median_prefill_ms=round(1000 * median(timings["prefill"][1:]), 3),
                            median_cached_step_ms=round(1000 * median(timings["decode"]), 3)
                            if timings["decode"] else None)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[73, 101])
    parser.add_argument("--compare-copy", action="store_true",
                        help="Also compare stronger attention with and without output bias on fresh library cases")
    args = parser.parse_args(argv)
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    base.reset_ssm_backend_cache()
    torch.set_num_threads(1)
    tokenizer = cases.load_tokenizer(args.tokenizer)
    modes = {"four_gram": CONTINUATION, "unigram": UNIGRAM}
    if args.compare_copy:
        modes.update(strong=STRONG, copy=COPY)
    report = dict(schema="viesi-tiny-qwen-segmentation-v1", checkpoint_gate_eligible=False,
                  device="cpu", threads=1, dtype="float32", torch=str(torch.__version__),
                  tokenizer_sha256=cases.TOKENIZER_SHA256, context_tokens=cases.LENGTH,
                  compact_vocab=CompactTokens.vocab_size, max_new_tokens=12, modes=modes,
                  coverage={mode: {name: cases.coverage(tokenizer, similar, options)
                                   for name, similar in (("theatre", False), ("similar", True))}
                            for mode, options in modes.items()}, runs=[])
    for seed in args.seeds:
        tok = CompactTokens(tokenizer)
        net, seen, stats = train(tok, seed)
        groups = prompts(tok, holdout=args.compare_copy)
        row = dict(seed=seed, **stats, all_ids=len(tok.original))
        print(json.dumps(row), flush=True)
        for mode, options in modes.items():
            row[mode] = evaluate(net, tok, groups, seen, options)
            print(json.dumps({mode: row[mode]}), flush=True)
        report["runs"].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
