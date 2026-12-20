"""Trace the content head at the first wrong digit on the frozen 4K CPU diagnostic."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch

from benchmarks import bench_mla_retrieval as base
from benchmarks.mla_four_records import TRIALS, four_record_case


def _peak(net, prefix, generated):
    """Replay only tokens already seen by the model, checking its next greedy token."""
    layer = net.layers[-1]["hybrid"].core
    ids = torch.tensor([prefix])
    length = len(prefix)
    fused = []
    hook = layer.q_kv.register_forward_hook(lambda module, args, output: fused.append(output))
    try:
        replay = net.prefill(ids, chunk_size=length, num_logits_to_keep=1)
    finally:
        hook.remove()
    if len(fused) != 1 or fused[0].shape[:2] != (1, length):
        raise RuntimeError("Expected one full Q/KV projection during replay")
    if replay.logits[0, -1].argmax().item() != generated:
        raise RuntimeError("Replay disagrees with cached generation")

    query, latent = fused[0].split((layer.hidden_size, layer.kv_latent_dim), dim=-1)
    q = layer._query(query, 1, length)[0, 0, -1]
    k = layer._keys(latent, 1, length)[0, 0]
    prior = net._ngram_memory.prepare(ids, None, 1).bias(length - 1, 1, 0, length)
    scores = (k @ q) * (layer.head_dim ** -.5) + prior[0, 0, 0]
    return scores.argmax().item()


def _classify(net, ids, generated, target, records):
    raw = base.Bytes().decode(generated)
    if base.exact(raw, target):
        return "exact"
    text = raw.lstrip()
    digit = next((i for i, c in enumerate(target) if text[i:i + 1] != c), None)
    if digit is None:  # Correct digits followed by extra non-whitespace output.
        return "other"
    offset = len(raw[:len(raw) - len(text)].encode()) + digit
    if offset == len(generated) == 12:  # Budget exhausted, no next prediction.
        return "other"
    token = generated[offset] if offset < len(generated) else base.Bytes.eos_token_id
    peak = _peak(net, ids + generated[:offset], token)
    prompt = bytes(ids)
    for value in records:
        start = prompt.index(value.encode())
        if start <= peak < start + len(value):
            if value != target:
                return "competitor"
            return "correct_peak" if peak == start + digit else "shifted"
    return "outside"


@torch.inference_mode()
def trace_errors(net) -> dict[str, int]:
    """Return 48 query outcomes and the number of all-correct four-query trials.

    The peak describes attention, not a causal attribution of the prediction.
    This diagnostic leaves the model's current n-gram prior unchanged.
    """
    layer = net.layers[-1]["hybrid"].core
    if (net.training or next(net.parameters()).device.type != "cpu"
            or not getattr(layer, "use_global_mla", False) or layer.global_retrieval_heads != 1
            or layer.rotary is not None or layer.zeta_rope or layer.global_kv_dtype != "native"
            or net._ngram_memory is None):
        raise ValueError("Expected CPU eval with one final Global MLA content head, native KV, no RoPE and a prior")
    counts = dict(exact=0, shifted=0, competitor=0, correct_peak=0, outside=0, other=0, strict=0)
    for trial in range(TRIALS):
        prompts, records = four_record_case(4096, trial)
        hits = 0
        for ids, target in zip(prompts, records, strict=True):
            generated = base.greedy(net, ids)
            kind = _classify(net, ids, generated, target, records)
            counts[kind] += 1
            hits += kind == "exact"
        counts["strict"] += hits == 4
    return counts


def paired_timing(net, before, after):
    """Warm both paths, then reverse their order on a second pass over the same inputs."""
    modes = {"before": before, "after": after}
    timings = {key: dict(prefill=[], decode=[]) for key in modes}
    for options in modes.values():
        net.configure_ngram_memory(**options)
        base.greedy(net, four_record_case(4096, 0)[0][0])
    for repeat in range(2):
        for trial in range(TRIALS):
            prompts, _ = four_record_case(4096, trial)
            ids = prompts[trial % 4]
            order = ("before", "after") if (trial + repeat) % 2 == 0 else ("after", "before")
            for key in order:
                net.configure_ngram_memory(**modes[key])
                base.greedy(net, ids, timings[key])
    return {
        key: dict(prefills=len(t["prefill"]), cached_steps=len(t["decode"]),
                  median_prefill_ms=round(1000 * median(t["prefill"]), 3),
                  median_cached_step_ms=round(1000 * median(t["decode"]), 3) if t["decode"] else None,
                  cache_bytes=t["cache_bytes"])
        for key, t in timings.items()
    }


def main(argv=None):
    from benchmarks.bench_mla_scaling import CONTINUATION, PRIOR, binding

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=101, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    base.reset_ssm_backend_cache()
    torch.set_num_threads(1)
    initial, seen, stats = base.train("aligned", args.seed, 500, "varied-passkey")
    net, _, _ = binding.continue_training(initial, seen, False, 200)
    report = dict(schema="viesi-tiny-error-trace-v1", checkpoint_gate_eligible=False,
                  device="cpu", threads=1, torch=str(torch.__version__), dtype="float32",
                  seed=args.seed, parameters=stats["parameters"], train_tokens=716800,
                  context_bytes=4096, results={})
    for name, options in (("before", PRIOR), ("double_region_gain", dict(PRIOR, gain=10.)),
                          ("after", CONTINUATION)):
        net.configure_ngram_memory(**options)
        report["results"][name] = dict(prior=options, **trace_errors(net))
    report["timings"] = paired_timing(net, PRIOR, CONTINUATION)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
