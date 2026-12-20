"""Interleaved CPU timing against a trusted earlier VIESI source checkout."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch

from benchmarks import bench_mla_scaling as scaling


def reference_model(src, net):
    """Load the previous package under an independent name and copy the same tensors."""
    path = src.resolve() / "__init__.py"
    spec = importlib.util.spec_from_file_location("_viesi_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    reference = module.ViesiModel(module.ViesiConfig.from_dict(net.config.to_dict())).eval()
    reference.load_state_dict(net.state_dict(), strict=True)
    return reference


@torch.inference_mode()
def compare(old, new, length):
    timings = {key: dict(prefill=[], decode=[]) for key in ("reference", "optimized")}
    models = {"reference": old, "optimized": new}
    for net in models.values():
        net.configure_ngram_memory(**scaling.CONTINUATION)
    warm = scaling.four_record_case(length, 0)[0][0]
    x = torch.tensor([warm])
    logits = [net.prefill(x, num_logits_to_keep=2).logits for net in models.values()]
    torch.testing.assert_close(*logits, atol=1e-4, rtol=1e-4)
    for net in models.values():
        scaling.base.greedy(net, warm)
    passed = 0
    for repeat in range(2):
        for trial in range(scaling.TRIALS):
            prompts, targets = scaling.four_record_case(length, trial)
            i = trial % 4
            order = list(models)
            if (repeat + trial) % 2:
                order.reverse()
            results = [scaling.base.greedy(models[k], prompts[i], timings[k]) for k in order]
            if results[0] != results[1]:
                raise AssertionError(f"Different greedy output for trial {trial} at {length}")
            if not repeat:
                passed += scaling.base.exact(scaling.base.Bytes().decode(results[0]), targets[i])
    if timings["reference"]["cache_bytes"] != timings["optimized"]["cache_bytes"]:
        raise AssertionError("Persistent cache size changed")
    result = dict(context_tokens=length, distinct_prompts=scaling.TRIALS, exact=passed,
                  identical_outputs=True, max_abs_logit_error=(logits[0] - logits[1]).abs().max().item())
    for name, data in timings.items():
        result[name] = dict(prefills=len(data["prefill"]), cached_steps=len(data["decode"]),
                            cache_bytes=data["cache_bytes"],
                            median_prefill_ms=round(1000 * median(data["prefill"]), 3),
                            median_cached_step_ms=round(1000 * median(data["decode"]), 3)
                            if data["decode"] else None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-src", type=Path, required=True, help="Trusted local reference src directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    scaling.base.reset_ssm_backend_cache()
    torch.set_num_threads(1)
    initial, seen, stats = scaling.base.train("aligned", 101, 500, "varied-passkey")
    new, _, _ = scaling.binding.continue_training(initial, seen, False, 200)
    old = reference_model(args.reference_src, new)
    report = dict(schema="viesi-tiny-reader-cost-v1", checkpoint_gate_eligible=False,
                  seed=101, train_tokens=716800, parameters=stats["parameters"], device="cpu",
                  threads=1, torch=str(torch.__version__), dtype="float32", tokenizer="UTF-8 bytes plus EOS",
                  prior=scaling.CONTINUATION, runs=[])
    for length in (4096, 32768):
        report["runs"].append(compare(old, new, length))
        print(json.dumps(report["runs"][-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
