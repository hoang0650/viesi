#!/usr/bin/env python3
"""Reproducible VIESI 0.3.8 vs a parameter-matched HF Llama on synthetic tokens."""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import statistics
import time
from pathlib import Path

import torch

from viesi import __version__, ViesiConfig, ViesiModel
from viesi.model.viesi_model import compile_decode_step, mark_cache_static


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def logits_argument(forward):
    parameters = inspect.signature(forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in parameters:
            return name
    raise ValueError("This Transformers version cannot request last-token-only logits")


def llama_config(cfg, target, context, backend):
    from transformers import LlamaConfig

    d, layers, vocab = cfg.hidden_dim, cfg.num_layers, cfg.vocab_size
    if d % cfg.num_heads:
        raise ValueError("Llama comparison requires hidden size divisible by head count")
    fixed = vocab * d + layers * (4 * d * d + 2 * d) + d
    intermediate = max(8, round((target - fixed) / (3 * d * layers * 8)) * 8)
    return LlamaConfig(
        vocab_size=vocab, hidden_size=d, intermediate_size=intermediate,
        num_hidden_layers=layers, num_attention_heads=cfg.num_heads,
        num_key_value_heads=cfg.num_heads, max_position_embeddings=context,
        tie_word_embeddings=True, attention_bias=False, mlp_bias=False,
        attention_dropout=0.0, attn_implementation=backend,
    )


def static_cache(model, ids, tokens):
    from transformers import StaticCache

    params = inspect.signature(StaticCache).parameters
    opts = {"config": model.config, "max_cache_len": ids.shape[1] + tokens}
    if "max_batch_size" in params:
        opts["max_batch_size"] = ids.shape[0]
    elif "batch_size" in params:
        opts["batch_size"] = ids.shape[0]
    if "device" in params:
        opts["device"] = ids.device
    if "dtype" in params:
        opts["dtype"] = model.dtype
    return StaticCache(**opts)


def input_tokens(seed, batch, length, vocab, device):
    generator = torch.Generator().manual_seed(seed + 1000003 * batch + length)
    return torch.randint(vocab, (batch, length), generator=generator).to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.memory_allocated(device)
    return None


def memory(device, baseline):
    if baseline is None:
        return None
    mb = 1024 ** 2
    allocated = torch.cuda.max_memory_allocated(device)
    return {
        "allocated_mib": allocated / mb,
        "reserved_mib": torch.cuda.max_memory_reserved(device) / mb,
        "baseline_allocated_mib": baseline / mb,
        "incremental_allocated_mib": (allocated - baseline) / mb,
    }


def time_call(fn, device):
    sync(device)
    start = time.perf_counter()
    fn()
    sync(device)
    return time.perf_counter() - start


def measure_prefill(model, kind, ids, device, warmup, runs, llama_logits):
    if kind == "viesi":
        def call():
            out = model.prefill(ids, num_logits_to_keep=1)
            assert out.cache is not None and out.logits.shape[1] == 1
    else:
        def call():
            # Native DynamicCache here; decode is always explicitly StaticCache.
            out = model(input_ids=ids, use_cache=True, **{llama_logits: 1})
            assert out.past_key_values is not None and out.logits.shape[1] == 1
    for _ in range(warmup):
        call()
    sync(device)
    baseline = reset_peak(device)
    samples = [1000 * time_call(call, device) for _ in range(runs)]
    return {"status": "ok", "p50_ms": statistics.median(samples),
            "samples_ms": samples, "peak_vram": memory(device, baseline)}


def measure_decode(model, kind, ids, args, compiled, llama_logits):
    device, length, batch = ids.device, ids.shape[1], ids.shape[0]
    warmup = args.decode_warmup
    total = warmup + args.runs * args.decode_tokens
    positions = torch.arange(length, device=device)
    position = torch.full((1,), length, dtype=torch.long, device=device)
    if kind == "viesi":
        initial = model.prefill(ids, num_logits_to_keep=1)
        cache = initial.cache
        first_logits = initial.logits

        def step(token, pos):
            return model.decode_one_token(token, cache).logits

        if compiled:
            mark_cache_static(cache)
    else:
        cache = static_cache(model, ids, total)
        initial = model(
            input_ids=ids, past_key_values=cache, cache_position=positions,
            use_cache=True, **{llama_logits: 1},
        )
        if initial.past_key_values is not cache:
            raise RuntimeError("Llama did not retain the requested StaticCache")
        first_logits = initial.logits

        def step(token, pos):
            return model(
                input_ids=token, past_key_values=cache, cache_position=pos,
                use_cache=True, **{llama_logits: 1},
            ).logits
    if first_logits.shape[1] != 1:
        raise RuntimeError("Decode prefill did not return last-token-only logits")
    token = first_logits[:, -1].argmax(-1, keepdim=True).contiguous()
    del initial, first_logits, positions
    if compiled:
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        torch._dynamo.mark_static_address(token)
        torch._dynamo.mark_static_address(position)
        if kind == "viesi":
            step = compile_decode_step(
                step, preserve_bf16_rounding=model.token_embedding.weight.dtype == torch.bfloat16
            )
        else:
            step = torch.compile(step, mode="reduce-overhead", fullgraph=True)

    def block(count):
        for _ in range(count):
            if compiled:
                torch.compiler.cudagraph_mark_step_begin()
            logits = step(token, position)
            token.copy_(logits[:, -1].argmax(-1, keepdim=True))
            position.add_(1)

    block(warmup)
    sync(device)
    graphs_warm = torch._dynamo.utils.counters["stats"]["unique_graphs"] if compiled else None
    baseline = reset_peak(device)
    times = [time_call(lambda: block(args.decode_tokens), device) for _ in range(args.runs)]
    seconds = statistics.median(times)
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"] if compiled else None
    breaks = sum(torch._dynamo.utils.counters["graph_break"].values()) if compiled else None
    return {
        "status": "ok", "p50_ms_per_step": 1000 * seconds / args.decode_tokens,
        "tokens_per_s_total": batch * args.decode_tokens / seconds,
        "tokens_per_s_per_sequence": args.decode_tokens / seconds,
        "samples_s": times, "graphs": graphs,
        "new_graphs_after_warmup": graphs - graphs_warm if compiled else None,
        "graph_breaks": breaks, "peak_vram": memory(device, baseline),
        "first_measured_context_tokens": length + warmup,
        "last_measured_context_tokens": length + total - 1,
        "cache": "VIESI static ring+SSM" if kind == "viesi" else "HF StaticCache",
    }


def capture(fn, device):
    try:
        return fn()
    except torch.cuda.OutOfMemoryError as exc:
        row = {"status": "oom", "error": str(exc).splitlines()[0][:400]}
    except (RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
        row = {"status": "error", "type": type(exc).__name__,
               "error": next((s for s in str(exc).splitlines() if s.strip()), "")[:400]}
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


@torch.inference_mode()
def main():
    import transformers
    from transformers import LlamaForCausalLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fast_e1.yaml")
    parser.add_argument("--prefill-lengths", type=int, nargs="+",
                        default=[512, 2048, 8192, 32768, 131072, 262144, 524288, 1000000])
    parser.add_argument("--decode-lengths", type=int, nargs="+", default=[4096, 131072])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--decode-warmup", type=int, default=16)
    parser.add_argument("--prefill-warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--mode", choices=["eager", "compiled", "both"], default="both")
    parser.add_argument("--out", default="bench_v038.json")
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("This benchmark requires bf16 CUDA; use --device cpu for a small smoke test")
    if device.type == "cpu" and args.mode != "eager":
        parser.error("Use --mode eager for CPU smoke")
    positive = [*args.prefill_lengths, *args.decode_lengths, *args.batches,
                args.runs, args.decode_warmup, args.decode_tokens]
    if min(positive) < 1 or args.prefill_warmup < 0:
        parser.error("Lengths, batch sizes, decode warmup, and repetitions must be positive")
    cfg = ViesiConfig.from_yaml(args.config)
    if not cfg.static_kv_cache:
        parser.error("Comparison requires a VIESI preset with static_kv_cache")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    max_context = max(max(args.prefill_lengths), max(args.decode_lengths) +
                      args.decode_warmup + args.runs * args.decode_tokens)
    torch.manual_seed(args.seed)
    viesi = ViesiModel(cfg).eval()
    target = parameter_count(viesi)
    llama_cfg = llama_config(cfg, target, max_context, "sdpa")
    report = {
        "viesi_version": __version__, "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "device": args.device, "dtype": str(dtype).split(".")[-1],
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "settings": vars(args), "models": {}, "cases": {},
        "method": {
            "weights": "synthetic seeded; not a model quality comparison",
            "measurement": "one model resident at a time; synchronized wall clock; last-token logits",
            "prefill": "includes building each native cache; VIESI chunked, Llama native with DynamicCache",
            "decode": "prefill/compile outside timing; continuous context across samples; includes greedy argmax",
            "vram": "PyTorch allocator MiB; decode baseline already includes model and prefill cache",
        },
    }
    output = Path(args.out)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)

    def record(key, kind, row):
        report["cases"].setdefault(key, {})[kind] = row
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(key, kind, json.dumps(row, ensure_ascii=False), flush=True)

    for kind in ("viesi", "llama"):
        torch.manual_seed(args.seed)
        if kind == "viesi":
            model = viesi.to(device=device, dtype=dtype)
            info = {"params": target, "ssm_backend": model.ssm_backend, "chunk_size": cfg.prefill_chunk_size}
            llama_logits = None
        else:
            model = LlamaForCausalLM(llama_cfg).eval().to(device=device, dtype=dtype)
            count = parameter_count(model)
            if abs(count - target) / target > 0.02:
                raise RuntimeError(f"Llama parameter mismatch >2%: {count} vs {target}")
            llama_logits = logits_argument(model.forward)
            info = {"params": count, "delta_pct": 100 * (count - target) / target,
                    "attention": llama_cfg._attn_implementation,
                    "intermediate_size": llama_cfg.intermediate_size}
        report["models"][kind] = info
        for length in args.prefill_lengths:
            ids = input_tokens(args.seed, 1, length, cfg.vocab_size, device)
            record(f"prefill_T{length}_B1", kind, capture(
                lambda: measure_prefill(model, kind, ids, device, args.prefill_warmup,
                                        args.runs, llama_logits), device))
            del ids
        for length in args.decode_lengths:
            for batch in args.batches:
                ids = input_tokens(args.seed, batch, length, cfg.vocab_size, device)
                for compiled in (False, True):
                    if args.mode != "both" and compiled != (args.mode == "compiled"):
                        continue
                    label = "compiled" if compiled else "eager"
                    record(f"decode_T{length}_B{batch}_{label}", kind, capture(
                        lambda: measure_decode(model, kind, ids, args, compiled, llama_logits), device))
                del ids
        del model
        if kind == "viesi":
            del viesi
        torch._dynamo.reset()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.fail_on_error and any(row["status"] != "ok"
                                  for case in report["cases"].values() for row in case.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
