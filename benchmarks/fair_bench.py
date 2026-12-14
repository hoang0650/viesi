#!/usr/bin/env python3
"""Fair VIESI fast_e1 vs same-size HF Llama bench.

Both sides use bf16, inference_mode, and last-token logits. Llama prefill uses
sdpa or flash-attn when that is how the installed transformers build was
configured; decode uses StaticCache and, unless --no-compile, torch.compile
mode=reduce-overhead. VIESI uses chunked prefill and the same compile flag on
decode_one_token. An uncompiled pass is always recorded.

Default lengths need a GPU. Pass --allow-cpu to run a tiny smoke on CPU
(the default 32K-128K grid is not meaningful there).

This script does not claim a winner. It writes the measurements it actually took.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import yaml


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values, pct):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


def _stats(samples):
    return {
        "n": len(samples),
        "p50_ms": _percentile(samples, 50),
        "p99_ms": _percentile(samples, 99),
        "mean_ms": sum(samples) / len(samples) if samples else None,
    }


def _peak_mb():
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024**2)


def _reset_mem():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _time_call(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    _reset_mem()
    for _ in range(runs):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return _stats(samples), _peak_mb()


def _llama(vocab, hidden, layers, heads, intermediate, dtype, device):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        max_position_embeddings=131072,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    return model, {
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "intermediate": intermediate,
        "attn_implementation": "sdpa",
        "params": sum(p.numel() for p in model.parameters()),
    }


def _estimate_llama_params(vocab, hidden, layers, intermediate):
    per_layer = 4 * hidden * hidden + 3 * hidden * intermediate + 2 * hidden
    return vocab * hidden + layers * per_layer + hidden


def _match_llama(vocab, hidden, layers, heads, target_params, dtype, device):
    best_inter = hidden
    best_err = abs(_estimate_llama_params(vocab, hidden, layers, hidden) - target_params)
    for intermediate in range(hidden, hidden * 8, 64):
        err = abs(_estimate_llama_params(vocab, hidden, layers, intermediate) - target_params)
        if err < best_err:
            best_inter, best_err = intermediate, err
    model, info = _llama(vocab, hidden, layers, heads, best_inter, dtype, device)
    info["param_estimate"] = _estimate_llama_params(vocab, hidden, layers, best_inter)
    return model, info


def _viesi(config_path, dtype, device):
    import viesi

    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    cfg = viesi.ViesiConfig.from_dict(raw)
    model = viesi.ViesiModel(cfg).to(device=device, dtype=dtype).eval()
    return model, {
        "profile": raw.get("profile"),
        "ssm_impl": cfg.ssm_impl,
        "ssm_backend": model.ssm_backend,
        "params": sum(p.numel() for p in model.parameters()),
        "prefill_chunk_size": cfg.prefill_chunk_size,
        "use_mod": cfg.use_mod,
        "use_moe": cfg.use_moe,
        "quantize_activations": cfg.quantize_activations,
        "use_recurrent_depth": cfg.use_recurrent_depth,
    }


def _compile(fn):
    return torch.compile(fn, mode="reduce-overhead")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair VIESI fast_e1 vs HF Llama benchmark")
    parser.add_argument("--config", default="configs/fast_e1.yaml")
    parser.add_argument("--prefill-lengths", type=int, nargs="+", default=[2048, 8192, 32768, 65536, 131072])
    parser.add_argument("--decode-lengths", type=int, nargs="+", default=[4096, 32768, 131072])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--out", default="fair_bench.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise SystemExit("CUDA is not available. Re-run with --allow-cpu for a smoke test.")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    if device.type == "cpu" and dtype == torch.bfloat16:
        dtype = torch.float32

    viesi, vinfo = _viesi(args.config, dtype, device)
    llama, linfo = _match_llama(
        viesi.config.vocab_size,
        viesi.config.hidden_dim,
        viesi.config.num_layers,
        viesi.config.num_heads,
        vinfo["params"],
        dtype,
        device,
    )
    report = {
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "viesi": vinfo,
        "llama": linfo,
        "compile": "torch.compile mode=reduce-overhead on decode; uncompiled pass recorded separately",
        "prefill": {},
        "decode": {},
        "notes": [
            "VIESI prefill is chunked and returns last-token logits.",
            "Llama prefill uses num_logits_to_keep=1 when that argument exists.",
            "Numbers are only those measured in this process.",
        ],
    }

    def viesi_prefill(ids):
        return viesi.prefill(ids, num_logits_to_keep=1).logits

    def llama_prefill(ids):
        try:
            return llama(input_ids=ids, use_cache=False, num_logits_to_keep=1).logits
        except TypeError:
            return llama(input_ids=ids, use_cache=False).logits[:, -1:]

    @torch.inference_mode()
    def measure_prefill(length):
        ids = torch.randint(0, viesi.config.vocab_size, (1, length), device=device)
        row = {}
        for name, fn in (("viesi", lambda: viesi_prefill(ids)), ("llama", lambda: llama_prefill(ids))):
            try:
                stats, peak = _time_call(fn, args.warmup, args.runs)
                row[name] = {"latency": stats, "peak_mem_mb": peak}
            except RuntimeError as exc:
                row[name] = {"error": str(exc).splitlines()[-1][:500]}
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        return row

    for length in args.prefill_lengths:
        report["prefill"][str(length)] = measure_prefill(length)
        print("prefill", length, report["prefill"][str(length)], flush=True)

    def decode_viesi(ids, ntok, compiled):
        out = viesi.prefill(ids, num_logits_to_keep=1)
        cache = out.cache
        tok = out.logits[:, -1:].argmax(-1)
        step = viesi.decode_one_token
        if compiled:
            step = _compile(step)
        _sync()
        t0 = time.perf_counter()
        for _ in range(ntok):
            out = step(tok, cache)
            cache = out.cache
            tok = out.logits[:, -1:].argmax(-1)
        _sync()
        return (time.perf_counter() - t0) / ntok

    def decode_llama(ids, ntok, compiled):
        try:
            from transformers import StaticCache

            cache = StaticCache(config=llama.config, max_batch_size=ids.shape[0], max_cache_len=ids.shape[1] + ntok + 1, device=device, dtype=dtype)
            out = llama(input_ids=ids, past_key_values=cache, use_cache=True, num_logits_to_keep=1)
        except Exception:
            out = llama(input_ids=ids, use_cache=True)
            cache = out.past_key_values
        tok = out.logits[:, -1:].argmax(-1)

        def step(token, past):
            try:
                return llama(input_ids=token, past_key_values=past, use_cache=True, cache_position=None, num_logits_to_keep=1)
            except TypeError:
                return llama(input_ids=token, past_key_values=past, use_cache=True)

        if compiled:
            step = _compile(step)
        _sync()
        t0 = time.perf_counter()
        for _ in range(ntok):
            out = step(tok, cache)
            cache = out.past_key_values
            tok = out.logits[:, -1:].argmax(-1)
        _sync()
        return (time.perf_counter() - t0) / ntok

    @torch.inference_mode()
    def measure_decode(length, batch, compiled):
        ids = torch.randint(0, viesi.config.vocab_size, (batch, length), device=device)
        row = {"compiled": compiled}
        for name, fn in (
            ("viesi", lambda: decode_viesi(ids, args.decode_tokens, compiled)),
            ("llama", lambda: decode_llama(ids, args.decode_tokens, compiled)),
        ):
            try:
                fn()
                _reset_mem()
                sec = fn()
                row[name] = {"sec_per_token": sec, "tok_per_s": (1.0 / sec) if sec else None, "peak_mem_mb": _peak_mb()}
            except RuntimeError as exc:
                row[name] = {"error": str(exc).splitlines()[-1][:500]}
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        return row

    for length in args.decode_lengths:
        for batch in args.batches:
            for compiled in (False, True):
                key = f"T{length}_B{batch}_{'compile' if compiled else 'eager'}"
                report["decode"][key] = measure_decode(length, batch, compiled)
                print("decode", key, report["decode"][key], flush=True)

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
