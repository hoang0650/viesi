#!/usr/bin/env python3
"""VIESI v0.3.8 long-context retrieval: trained synthetic passkeys or real checkpoints."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from bench_v038 import llama_config, logits_argument, memory, parameter_count, reset_peak, static_cache, sync
from niah_global import global_attention
from viesi import __version__, ViesiConfig, ViesiModel
from viesi.model.hybrid_block import MultiHeadLatentAttention
from viesi.model.mamba2_block import fused_rms_norm
from viesi.model.viesi_model import compile_decode_step, mark_cache_static

MODELS = ("sliding", "global", "llama")
NAMES = {"sliding": "VIESI Sliding-Window", "global": "VIESI Global MLA", "llama": "HF Llama"}
WINDOW = 512
KEY_MARKER, QUERY_MARKER = 1, 2
KEY_LEN = 6
SYNTHETIC_LENGTHS = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
CHECKPOINT_LENGTHS = (4096, 16384, 32768, 65536, 131072, 262144)
SYNTHETIC_DEPTHS = (0., .25, .5, .75, 1.)
CHECKPOINT_DEPTHS = (0., .1, .25, .5, .75, .9, 1.)
FALLBACK_CORPUS = """An archivist walked through the town at sunrise. The stone bridge crossed a shallow river.
The northern library held maps of coastlines, margins filled with notes from earlier journeys.
A carpenter measured the window twice before cutting a frame. Nearby, a baker prepared bread
for a market that opened at noon. Small boats moved quietly along the quay as the wind softened.
No single account agreed on when the trail first opened; the council copied each witness statement.
Over the following weeks, the museum sorted its photographs by location and century."""
NEEDLE_TEXT = "The secret city code for this document is {key}."
QUESTION_TEXT = "\n\nQuestion: What is the secret city code for this document? Reply with the seven digits only.\nAnswer:"


def stable_seed(seed, *parts):
    text = "|".join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") & ((1 << 63) - 1)


def synthetic_case(length, depth, vocab, generator):
    """Length is the prompt token count (does not include answer tokens)."""
    room = length - KEY_LEN - 2
    if room < 0:
        raise ValueError("Prompt too short for a six-token passkey and markers")
    distractors = torch.randint(16, vocab, (room,), generator=generator)
    answer = torch.randint(16, vocab, (KEY_LEN,), generator=generator)
    pos = round(depth * room)
    prompt = torch.cat((distractors[:pos], torch.tensor([KEY_MARKER]), answer,
                        distractors[pos:], torch.tensor([QUERY_MARKER])))
    return prompt, answer, pos


def text_case(length, depth, tokenizer, corpus_ids, seed):
    answer = str(random.Random(seed).randint(1_000_000, 9_999_999))
    needle = tokenizer.encode("\n\n" + NEEDLE_TEXT.format(key=answer) + "\n\n", add_special_tokens=False)
    query = tokenizer.encode(QUESTION_TEXT, add_special_tokens=False)
    prompt_start = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    room = length - len(needle) - len(query) - len(prompt_start)
    if room < 0 or not corpus_ids:
        raise ValueError("Corpus or context is too small for the text probe")
    offset = seed % len(corpus_ids)
    rotated = corpus_ids[offset:] + corpus_ids[:offset]
    noise = (rotated * math.ceil(room / len(rotated)))[:room]
    slot = round(depth * room)
    prompt = prompt_start + noise[:slot] + needle + noise[slot:] + query
    return torch.tensor(prompt), answer, slot + len(prompt_start)


def score_text(answer, prediction):
    text = prediction.strip().strip(" .,:;!\"'\t\r\n")
    return text == answer, bool(re.search(r"(?<!\d)" + re.escape(answer) + r"(?!\d)", text))


def global_forward(layer, x, kv_cache=None, use_cache=False, **kwargs):
    """Benchmark-only override on one model instance, not an installed-model edit."""
    use_cache = use_cache or kv_cache is not None
    h = fused_rms_norm(x, layer.norm)
    q_projection, latent = layer._q_and_latent(h)
    q = layer._shape(q_projection, x.shape[0], x.shape[1])
    out, cache = global_attention(layer, q, latent, kv_cache, use_cache)
    y = x + layer.o_proj(layer.dropout(out.transpose(1, 2).reshape_as(x)))
    return (y, cache) if use_cache else y


def set_global_layer(model, layer_number, latent_dim):
    """CLI layer number is one-based: for fast_e1, layer 8 is index 7."""
    if layer_number < 1 or layer_number > len(model.layers):
        raise ValueError("Global layer number is out of range")
    block = model.layers[layer_number - 1]["hybrid"]
    core = block.core
    if not block.use_attention or not isinstance(core, MultiHeadLatentAttention):
        raise ValueError(f"Layer {layer_number} is an SSM, not an MLA layer")
    if getattr(core, "use_global_mla", False):
        if core.kv_latent_dim != latent_dim:
            raise ValueError("Checkpoint Global MLA latent dimension differs from requested evaluation")
        return model
    if core.kv_latent_dim != latent_dim:
        raise ValueError("Global MLA must be constructed at the intended latent size before loading weights")
    if getattr(core, "zeta_rope", False):
        raise ValueError("Benchmark global override does not implement zeta RoPE")
    core.forward = MethodType(global_forward, core)
    return model


def synthetic_config(args):
    if args.smoke_test:
        return ViesiConfig(vocab_size=256, hidden_dim=32, num_layers=4,
                           attention_interval=2, num_heads=4, latent_dim=8, use_bitlinear=False,
                           use_moe=False, use_mod=False, use_recurrent_depth=False, ssm_impl="mamba2",
                           ssm_headdim=16, ssm_d_state=8, static_kv_cache=True,
                           prefill_chunk_size=1024)
    cfg = ViesiConfig.from_yaml(args.config)
    cfg.vocab_size = args.vocab_size
    # Compensate for the reduced tied embedding matrix with a denser FFN.
    # Match actual instantiated parameter counts below rather than comparing nominal sizes.
    with torch.device("meta"):
        base = parameter_count(ViesiModel(cfg))
    original_ffn = int(cfg.hidden_dim * cfg.mod_moe.expert_ffn_mult)
    change = (args.target_params - base) / (3 * cfg.hidden_dim * cfg.num_layers)
    new_ffn = max(8, round((original_ffn + change) / 8) * 8)
    cfg.mod_moe.expert_ffn_mult = new_ffn / cfg.hidden_dim
    return cfg


def fresh_global(model, layer_number, latent_dim):
    old = model.layers[layer_number - 1]["hybrid"].core
    replacement = MultiHeadLatentAttention(old.hidden_size, old.num_heads, latent_dim,
                                           dropout=old.dropout_p, use_bitlinear=False)
    model.layers[layer_number - 1]["hybrid"].core = replacement
    return set_global_layer(model, layer_number, latent_dim)


def training_examples(args, step, vocab):
    g = torch.Generator().manual_seed(stable_seed(args.seed, "train", step))
    choices = (256, 512) if args.smoke_test else (1024, 1536, 2048, 3072, 4096)
    length = choices[step % len(choices)]
    pairs = [synthetic_case(length, SYNTHETIC_DEPTHS[(step * args.train_batch + i) % 5], vocab, g)
             for i in range(args.train_batch)]
    seq = torch.stack([torch.cat((a, b)) for a, b, _ in pairs])
    return seq[:, :-1], seq[:, -KEY_LEN:]


def train_model(model, kind, vocab, args, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.train_steps)
    report = {"steps": args.train_steps, "first_loss": None, "last_loss": None}
    llama_key = logits_argument(model.forward) if kind == "llama" else None
    for step in range(args.train_steps):
        ids, targets = training_examples(args, step, vocab)
        ids, targets = ids.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if kind == "llama":
                logits = model(input_ids=ids, use_cache=False, **{llama_key: KEY_LEN}).logits
            else:
                logits = model(ids, use_cache=False, num_logits_to_keep=KEY_LEN).logits
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()
        schedule.step()
        if step in (0, args.train_steps - 1):
            value = float(loss.detach().cpu())
            if not math.isfinite(value):
                raise RuntimeError(f"Training loss became non-finite at step {step}")
            if step == 0:
                report["first_loss"] = value
            report["last_loss"] = value
    model.eval()
    return report


@dataclass
class Runner:
    model: object
    kind: str
    device: torch.device
    compiled: bool
    # Llama uses StaticCache for decode, not a silent DynamicCache fallback.
    def execute(self, ids, ntok, prefill_runs):
        kind, model, device = self.kind, self.model, self.device
        length = ids.shape[1]
        prefill_samples = []
        peak_alloc = peak_reserved = None
        llama_key = logits_argument(model.forward) if kind == "llama" else None
        position = torch.arange(length, device=device) if kind == "llama" else None

        def prepare():
            if kind != "llama":
                out = model.prefill(ids, num_logits_to_keep=1)
                return out.logits, out.cache
            cache = static_cache(model, ids, ntok + 2)
            out = model(input_ids=ids, past_key_values=cache, cache_position=position,
                        use_cache=True, **{llama_key: 1})
            if out.past_key_values is not cache:
                raise RuntimeError("Llama did not retain StaticCache")
            return out.logits, cache

        def track(base):
            nonlocal peak_alloc, peak_reserved
            m = memory(device, base)
            if m:
                peak_alloc = max(peak_alloc or 0, m["allocated_mib"])
                peak_reserved = max(peak_reserved or 0, m["reserved_mib"])

        logits = cache = None
        for _ in range(prefill_runs):
            logits = cache = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            base = reset_peak(device)
            sync(device)
            start = time.perf_counter()
            logits, cache = prepare()
            sync(device)
            prefill_samples.append((time.perf_counter() - start) * 1000)
            track(base)
        tok = logits[:, -1].argmax(-1, keepdim=True).contiguous()
        pos = torch.full((1,), length, dtype=torch.long, device=device)
        outputs = torch.empty(ids.shape[0], ntok, dtype=ids.dtype, device=device)
        graphs_warm = breaks = samples = None
        if kind == "llama":
            def step(token, at):
                return model(input_ids=token, past_key_values=cache, cache_position=at,
                             use_cache=True, **{llama_key: 1}).logits
        else:
            def step(token, _at):
                return model.decode_one_token(token, cache).logits
        if self.compiled:
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            torch._dynamo.mark_static_address(tok)
            torch._dynamo.mark_static_address(pos)
            if kind != "llama":
                mark_cache_static(cache)
                step = compile_decode_step(step, preserve_bf16_rounding=True)
            else:
                step = torch.compile(step, mode="reduce-overhead", fullgraph=True)
            # Warm on a single authentic token. Its answer is kept, its compile
            # and first step time are excluded from steady-state throughput.
            outputs[:, 0].copy_(tok[:, 0])
            torch.compiler.cudagraph_mark_step_begin()
            tok.copy_(step(tok, pos)[:, -1].argmax(-1, keepdim=True))
            pos.add_(1)
            sync(device)
            graphs_warm = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        first = 1 if self.compiled else 0
        base = reset_peak(device)
        sync(device)
        start = time.perf_counter()
        for i in range(first, ntok):
            outputs[:, i].copy_(tok[:, 0])
            if i + 1 < ntok:
                if self.compiled:
                    torch.compiler.cudagraph_mark_step_begin()
                tok.copy_(step(tok, pos)[:, -1].argmax(-1, keepdim=True))
                pos.add_(1)
        sync(device)
        elapsed = time.perf_counter() - start
        track(base)
        if self.compiled:
            graphs = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
            samples = graphs - graphs_warm
            breaks = int(sum(torch._dynamo.utils.counters["graph_break"].values()))
        # Only steps actually timed count: first token is produced by prefill.
        timed = max(0, ntok - first - 1)
        return outputs[0].cpu(), {
            "prefill_p50_ms": statistics.median(prefill_samples), "prefill_ms": prefill_samples,
            "decode_tokens_timed": timed, "decode_tok_per_s": timed / elapsed if timed else None,
            "peak_vram_allocated_mib": peak_alloc, "peak_vram_reserved_mib": peak_reserved,
            "compiled": self.compiled, "graphs_after_warmup": samples, "graph_breaks": breaks,
        }



def gqa_llama(cfg, target, max_context, backend):
    c = llama_config(cfg, target, max_context, backend)
    h, d, layers = cfg.num_heads, cfg.hidden_dim, cfg.num_layers
    group = next((n for n in (4, 2, 1) if n < h and h % n == 0), 1)
    c.num_key_value_heads = group
    fixed = cfg.vocab_size * d + layers * (2*d*d + 2*d*(d//h)*group + 2*d) + d
    c.intermediate_size = max(8, round((target - fixed) / (layers * 3*d*8)) * 8)
    return c


def load_text_model(kind, path, args, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.tokenizer is None:
        tokenizer_path = path
    else:
        tokenizer_path = args.tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False)
    if kind == "llama":
        net = AutoModelForCausalLM.from_pretrained(path, attn_implementation=args.llama_attention,
                                                   dtype=dtype, trust_remote_code=False)
        if net.config.model_type != "llama":
            raise ValueError("The Llama path must name a trained Llama checkpoint")
        return net.to(device).eval(), tokenizer

    # The 0.3.8 legacy HF exporter predates complete serialization of the
    # backbone. Accept a native core_config, or require its original YAML.
    from viesi.export.hf_export import ViesiForCausalLM, ViesiHFConfig

    source = Path(path)
    raw = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if "core_config" in raw:
        native_cfg = ViesiConfig.from_dict(raw["core_config"])
    elif args.checkpoint_config:
        native_cfg = ViesiConfig.from_yaml(args.checkpoint_config)
    else:
        raise ValueError("Legacy 0.3.8 HF checkpoints need --checkpoint-config with the original native YAML")
    wrapper = ViesiForCausalLM(ViesiHFConfig.from_viesi_config(native_cfg))
    wrapper.model = ViesiModel(native_cfg)
    if kind == "global":
        if getattr(wrapper.model.config, "global_mla_layer_idx", None) is not None:
            set_global_layer(wrapper.model, args.global_layer, args.global_latent)
        else:
            fresh_global(wrapper.model, args.global_layer, args.global_latent)
    elif getattr(wrapper.model.config, "global_mla_layer_idx", None) is not None:
        raise ValueError("The sliding checkpoint must not enable a global MLA layer")

    if (source / "model.safetensors").is_file():
        from safetensors.torch import load_file
        weights = load_file(str(source / "model.safetensors"))
    elif (source / "pytorch_model.bin").is_file():
        weights = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
    else:
        from transformers.modeling_utils import load_sharded_checkpoint
        load_sharded_checkpoint(wrapper, str(source), strict=True)
        weights = None
    if weights is not None:
        if any(k.startswith("model.") for k in weights):
            wrapper.load_state_dict(weights, strict=True)
        else:
            wrapper.model.load_state_dict(weights, strict=True)
    return wrapper.model.to(device=device, dtype=dtype).eval(), tokenizer


def vram_floor(model, kind, device, length, output_len):
    if kind != "llama" or device.type != "cuda":
        return None
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    kv = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * (length + output_len + 2)
    lower = weights + kv * model.dtype.itemsize
    cap = torch.cuda.get_device_properties(device).total_memory
    return {"required_lower_bound_mib": lower / 1024**2} if lower > cap else None


def evaluation_cell(runner, kind, length, depth, repetition, args, vocab, tokenizer, corpus_ids):
    seed = stable_seed(args.seed, "holdout", length, depth, repetition)
    # No training draw shares this seed namespace.
    if args.mode == "synthetic":
        prompt, answer, start = synthetic_case(length, depth, vocab, torch.Generator().manual_seed(seed))
        max_tokens = KEY_LEN
    else:
        prompt, answer, start = text_case(length, depth, tokenizer, corpus_ids, seed)
        max_tokens = args.max_new_tokens
    row = {"model": kind, "length": length, "depth": depth, "trial": repetition,
           "seed": seed, "needle_start": start, "distance_from_query_tokens": length - 1 - start,
           "inside_window": length - 1 - start < WINDOW}
    impossible = vram_floor(runner.model, kind, runner.device, length, max_tokens)
    if impossible:
        return {**row, "status": "oom_lower_bound", **impossible}
    try:
        with torch.inference_mode():
            prediction, stats = runner.execute(prompt[None].to(runner.device), max_tokens, args.prefill_runs)
        if args.mode == "synthetic":
            hits = prediction.eq(answer)
            score = {"exact": bool(hits.all()), "token_accuracy": float(hits.float().mean()),
                     "expected": answer.tolist(), "prediction": prediction.tolist()}
        else:
            text = tokenizer.decode(prediction.tolist(), skip_special_tokens=True)
            exact, substring = score_text(answer, text)
            score = {"exact": exact, "substring": substring, "expected": answer, "prediction": text}
        return {**row, "status": "ok", **score, **stats}
    except torch.cuda.OutOfMemoryError as exc:
        result = {**row, "status": "oom", "error": str(exc).splitlines()[0][:500]}
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        result = {**row, "status": "error", "error": f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:500]}"}
    gc.collect()
    if runner.device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def successful(rows):
    return [r for r in rows if r.get("status") == "ok"]


def percent(rows, metric="exact"):
    items = [r[metric] for r in successful(rows) if metric in r]
    return f"{100 * sum(items) / len(items):.1f}% ({len(items)})" if items else "N/A"


def markdown(report):
    rows = report["cells"]
    secondary = "token_accuracy" if report["mode"] == "synthetic" else "substring"
    out = ["| Model | Exact | Inside W=512 | Outside W=512 | 64K+ | " + secondary + " |",
           "|---|---:|---:|---:|---:|---:|"]
    for kind in MODELS:
        rs = [r for r in rows if r["model"] == kind]
        scores = [percent(rs), percent([r for r in rs if r["inside_window"]]),
                  percent([r for r in rs if not r["inside_window"]]),
                  percent([r for r in rs if r["length"] >= 65536]), percent(rs, secondary)]
        out.append("| " + " | ".join([NAMES[kind], *scores]) + " |")
    out.extend(["", "| Model | Context | Prefill p50 ms | Peak allocated MiB | OK / attempted |",
                "|---|---:|---:|---:|---:|"])
    for kind in MODELS:
        for length in report["lengths"]:
            group = [r for r in rows if r["model"] == kind and r["length"] == length]
            ok = successful(group)
            ms = statistics.median([r["prefill_p50_ms"] for r in ok]) if ok else None
            mem = [r["peak_vram_allocated_mib"] for r in ok if r["peak_vram_allocated_mib"] is not None]
            code = "OOM" if group and all(r["status"].startswith("oom") for r in group) else "N/A"
            out.append(f"| {NAMES[kind]} | {length:,} | " +
                       (f"{ms:.2f}" if ms is not None else code) + " | " +
                       (f"{max(mem):.1f}" if mem else code) + f" | {len(ok)} / {len(group)} |")
    return "\n".join(out) + "\n"


def heatmap(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows, lengths, depths = report["cells"], report["lengths"], report["depths"]
    fig, axes = plt.subplots(1, 3, figsize=(max(13, 2 * len(lengths)), 4.5),
                             layout="constrained", facecolor="white")
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#e3e5e7")
    for ax, kind in zip(axes, MODELS):
        table = np.full((len(depths), len(lengths)), np.nan)
        labels = {}
        peak_labels = []
        for j, length in enumerate(lengths):
            col = [r for r in rows if r["model"] == kind and r["length"] == length]
            peaks = [r["peak_vram_allocated_mib"] for r in successful(col)
                     if r["peak_vram_allocated_mib"] is not None]
            peak_labels.append(f"{length:,}\n" + (f"{max(peaks):.0f} MiB" if peaks else "–"))
            for i, depth in enumerate(depths):
                cell = [r for r in col if r["depth"] == depth]
                ok = successful(cell)
                if ok:
                    acc = sum(r["exact"] for r in ok) / len(ok)
                    table[i, j] = acc
                    labels[i, j] = f"{acc:.0%}" + ("*" if len(ok) != len(cell) else "")
                else:
                    labels[i, j] = ("OOM" if any(r["status"].startswith("oom") for r in cell)
                                    else ("ERR" if any(r["status"] == "error" for r in cell) else "–"))
        image = ax.imshow(np.ma.masked_invalid(table), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), label in labels.items():
            ax.text(j, i, label, ha="center", va="center", fontsize=7,
                    color="white" if table[i, j] > .63 else "#18212b")
        ax.set_title(NAMES[kind])
        ax.set_xticks(range(len(lengths)), peak_labels, fontsize=7)
        ax.set_yticks(range(len(depths)), [f"{x:.0%}" for x in depths], fontsize=8)
        ax.set_xlabel("Prompt tokens / peak allocated VRAM")
    axes[0].set_ylabel("Needle depth")
    fig.colorbar(image, ax=axes, fraction=.024, label="Exact match")
    fig.suptitle("Needle-in-a-Haystack • " + report["mode"] +
                 (" (smoke only)" if report["smoke_test"] else ""))
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetic", "checkpoint"], default="synthetic")
    parser.add_argument("--config", default="configs/fast_e1.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--global-checkpoint")
    parser.add_argument("--llama-checkpoint")
    parser.add_argument("--checkpoint-config")
    parser.add_argument("--tokenizer")
    parser.add_argument("--corpus", type=Path, help="UTF-8 plain text; defaults to a built-in neutral corpus")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--depths", type=float, nargs="+")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--train-steps", type=int, default=1800)
    parser.add_argument("--train-batch", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--target-params", type=int, default=139_000_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--global-layer", type=int, default=8, help="one-based layer number")
    parser.add_argument("--global-latent", type=int, choices=[64, 128], default=64)
    parser.add_argument("--prefill-runs", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--llama-attention", choices=["sdpa", "flash_attention_2"], default="sdpa")
    parser.add_argument("--compile", action="store_true", help="compile sliding-window VIESI and Llama; Global MLA is eager")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        if args.mode != "synthetic":
            parser.error("Smoke mode trains tiny synthetic models; checkpoint mode requires real local weights")
        args.lengths = args.lengths or [256, 1024]
        args.trials, args.train_steps, args.prefill_runs = 1, 50, 1
        args.global_layer, args.global_latent = 2, 64
        if args.output_dir == Path("benchmarks/results"):
            args.output_dir /= "smoke"
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("GPU runs require bf16 CUDA. For smoke, use --smoke-test --device cpu.")
    if min(args.trials, args.train_steps, args.train_batch, args.prefill_runs) < 1 or args.max_new_tokens < 2:
        parser.error("Positive trial/run/training counts and at least 2 generated tokens required")
    if args.mode == "checkpoint" and not args.checkpoint:
        parser.error("--mode checkpoint requires --checkpoint with trained weights")
    if args.mode == "synthetic" and args.vocab_size <= 16:
        parser.error("Synthetic vocabulary must leave room for data tokens")
    lengths = sorted(set(args.lengths or (SYNTHETIC_LENGTHS if args.mode == "synthetic" else CHECKPOINT_LENGTHS)))
    depths = sorted(set(args.depths or (SYNTHETIC_DEPTHS if args.mode == "synthetic" else CHECKPOINT_DEPTHS)))
    if lengths[0] <= KEY_LEN + 2 or any(not 0 <= d <= 1 for d in depths):
        parser.error("Invalid lengths or needle depths")
    corpus = args.corpus.read_text(encoding="utf-8") if args.corpus else FALLBACK_CORPUS
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    max_context = max(4096, max(lengths)) + args.max_new_tokens + 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"niah_v040_{args.mode}.json"
    report = {"schema": 1, "mode": args.mode, "smoke_test": args.smoke_test, "window": WINDOW,
              "viesi_version": __version__, "torch": torch.__version__,
              "settings": vars(args), "lengths": lengths, "depths": depths,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "dtype": str(dtype), "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(),
              "models": {}, "cells": [],
              "notes": ["Synthetic uses trained weights; smoke accuracy is not an architecture claim.",
                        "Exact is greedy retrieval; summaries omit missing/OOM cells and show denominators.",
                        "Inside-window means the entire needle starts within 512 tokens of the final query token.",
                        "Global exact attention is eager and quadratic in full prompt time."]}
    def save():
        output.write_text(json.dumps(report, indent=2, default=str, allow_nan=False), encoding="utf-8")

    checkpoints = {"sliding": args.checkpoint, "global": args.global_checkpoint, "llama": args.llama_checkpoint}
    target = None
    for kind in MODELS:
        torch.manual_seed(args.seed)
        model = tokenizer = None
        skipped = None
        try:
            if args.mode == "synthetic":
                from transformers import LlamaForCausalLM
                cfg = synthetic_config(args)
                if kind == "llama":
                    model = LlamaForCausalLM(gqa_llama(cfg, target, max_context, args.llama_attention))
                else:
                    model = ViesiModel(cfg)
                    if kind == "global":
                        fresh_global(model, args.global_layer, args.global_latent)
                count = parameter_count(model)
                target = count if target is None else target
                # Tiny smoke profile may not meet the production sizing bound.
                if not args.smoke_test and (abs(target - args.target_params) / args.target_params > .02
                                            or abs(count - target) / target > .02):
                    raise ValueError("Synthetic comparison fell outside the 2% parameter budget")
                model.to(device)
                training = train_model(model, kind, cfg.vocab_size, args, device)
                model.to(dtype=dtype).eval()
                vocab = cfg.vocab_size
                corpus_ids = []
            elif checkpoints[kind]:
                model, tokenizer = load_text_model(kind, checkpoints[kind], args, device, dtype)
                count = parameter_count(model)
                target = count if target is None else target
                if abs(count - target) / target > .02:
                    raise ValueError("Checkpoints differ in parameter count by more than 2%")
                training, vocab = None, tokenizer.vocab_size
                corpus_ids = tokenizer.encode(corpus, add_special_tokens=False)
            else:
                skipped = "missing_checkpoint"
        except torch.cuda.OutOfMemoryError:
            skipped = "oom_training" if args.mode == "synthetic" else "oom_loading_checkpoint"
        except (RuntimeError, ValueError, ImportError, OSError) as exc:
            skipped = "error"
            report["models"][kind] = {"status": skipped, "error": str(exc)[:600]}
        if skipped:
            report["models"].setdefault(kind, {"status": skipped})
            for length in lengths:
                for depth in depths:
                    for rep in range(args.trials):
                        report["cells"].append({"model": kind, "length": length, "depth": depth,
                                                "trial": rep, "status": skipped})
            save()
        else:
            compile_path = device.type == "cuda" and kind != "global" and (args.compile or args.mode == "checkpoint")
            report["models"][kind] = {"status": "ok", "params": count, "train": training,
                                      "compiled_decode": compile_path,
                                      "global_layer_number": args.global_layer if kind == "global" else None,
                                      "global_latent": args.global_latent if kind == "global" else None}
            runner = Runner(model, kind, device, compile_path)
            for length in lengths:
                for depth in depths:
                    for rep in range(args.trials):
                        row = evaluation_cell(runner, kind, length, depth, rep, args, vocab, tokenizer, corpus_ids)
                        report["cells"].append(row)
                        print(kind, length, depth, rep, row["status"], row.get("exact"), flush=True)
                    save()
            del runner
        del model, tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = markdown(report)
    (args.output_dir / f"niah_v040_{args.mode}.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    heatmap(report, args.output_dir / "niah_v040_heatmap.png")
    if args.smoke_test and any(row["status"] != "ok" or row.get("graph_breaks", 0) not in (None, 0)
                               for row in report["cells"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
