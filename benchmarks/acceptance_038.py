"""RTX 4090 acceptance: 4K/batch-1 decode and 512-8K prefill (bf16).

Run from an installed checkout with TORCH_LOGS=recompiles,graph_breaks.
This uses synthetic tokens, not a model-quality benchmark.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
import torch._dynamo as dynamo

from viesi.model.attention_cache import AttnRing
from viesi.model.viesi_model import ViesiConfig, ViesiModel, compile_decode_step, mark_cache_static


def median_time(fn, repeats):
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    return statistics.median(times)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fast_e1.yaml")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--require-300", action="store_true")
    parser.add_argument("--measure-1m", action="store_true")
    args = parser.parse_args()
    if min(args.tokens, args.repeats) < 1:
        parser.error("tokens and repeats must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("bf16 CUDA required")
    torch.manual_seed(38)
    config = ViesiConfig.from_yaml(args.config)
    model = ViesiModel(config).eval().to(device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(config.vocab_size, (1, 8192), device="cuda")
    prefill = {}
    for length in (512, 2048, 4096, 8192):
        prefix = ids[:, :length].contiguous()
        model.prefill(prefix)
        prefill[length] = 1000 * median_time(lambda: model.prefill(prefix), args.repeats)
    long_context = None
    if args.measure_1m:
        million = torch.randint(config.vocab_size, (1, 1_000_000), device="cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        long_out = model.prefill(million)
        torch.cuda.synchronize()
        long_context = {
            "tokens": million.shape[1],
            "prefill_seconds": time.perf_counter() - started,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        }
        del long_out, million
    initial = model.prefill(ids[:, :4096].contiguous())
    rings = [layer for layer in initial.cache.hybrid if isinstance(layer, AttnRing)]
    if not rings or not all(r.use_flash for r in rings):
        raise SystemExit("FlashAttention KV-cache backend was not selected")
    token = initial.logits[:, -1].argmax(-1, keepdim=True).contiguous()
    mark_cache_static(initial.cache)
    dynamo.mark_static_address(token)
    dynamo.reset()
    dynamo.utils.counters.clear()
    compiled = compile_decode_step(model.decode_one_token, preserve_bf16_rounding=True)

    def decode(count):
        for _ in range(count):
            torch.compiler.cudagraph_mark_step_begin()
            logits = compiled(token, initial.cache).logits
            token.copy_(logits[:, -1].argmax(-1, keepdim=True))

    decode(16)
    graphs_after_warmup = dynamo.utils.counters["stats"]["unique_graphs"]
    duration = median_time(lambda: decode(args.tokens), args.repeats)
    graphs = dynamo.utils.counters["stats"]["unique_graphs"]
    breaks = sum(dynamo.utils.counters["graph_break"].values())
    speed = args.tokens / duration
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "ssm_backend": model.ssm_backend,
        "flash_kvcache": True,
        "batch": 1,
        "prompt_tokens": 4096,
        "decode_toks_per_sec": speed,
        "prefill_median_ms": prefill,
        "long_context": long_context,
        "unique_graphs": graphs,
        "recompiles_after_warmup": graphs - graphs_after_warmup,
        "graph_breaks": breaks,
    }, indent=2))
    if graphs != 1 or breaks or (args.require_300 and speed < 300):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
