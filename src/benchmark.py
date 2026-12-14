from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List
import yaml
import torch
import torch.nn as nn

from model.viesi_model import ViesiConfig, ViesiModel


class DenseTransformerBaseline(nn.Module):
    """Comparable standard dense Transformer baseline for latency/memory benchmarking."""

    def __init__(self, vocab_size: int, hidden_dim: int, num_layers: int, num_heads: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        seq_len = input_ids.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
        h = self.encoder(x, mask=causal_mask, is_causal=True)
        return self.lm_head(self.norm(h))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


def measure_model_latency(
    fn,
    input_ids: torch.Tensor,
    device: torch.device,
    warmup: int = 2,
    runs: int = 5,
) -> Dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        _ = fn(input_ids)
    _sync(device)

    latencies_ms: List[float] = []
    for _ in range(runs):
        _sync(device)
        t0 = time.perf_counter()
        _ = fn(input_ids)
        _sync(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    total_tokens = input_ids.numel()
    tokens_per_sec = (total_tokens / (mean_ms / 1000.0)) if mean_ms > 0 else 0.0

    return {
        "mean_ms": mean_ms,
        "p50_ms": _percentile(latencies_ms, 50.0),
        "p95_ms": _percentile(latencies_ms, 95.0),
        "p99_ms": _percentile(latencies_ms, 99.0),
        "tokens_per_sec": tokens_per_sec,
        "peak_vram_mb": peak_mem_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Final VIESI benchmark harness")
    parser.add_argument("--config", type=Path, default=Path("configs/balanced.yaml"))
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out-json", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("benchmark_report.md"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with args.config.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    cfg = ViesiConfig.from_dict(raw_cfg)
    viesi = ViesiModel(cfg).to(device).eval()
    baseline = DenseTransformerBaseline(
        vocab_size=cfg.vocab_size,
        hidden_dim=cfg.hidden_dim,
        num_layers=min(cfg.num_layers, 4),
        num_heads=cfg.num_heads,
    ).to(device).eval()

    results: Dict[str, Any] = {
        "hardware": {
            "platform": platform.platform(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
        },
        "config_profile": raw_cfg.get("profile", "custom"),
        "benchmarks": [],
    }

    with torch.inference_mode():
        for seq_len in args.context_lengths:
            ids = torch.randint(0, cfg.vocab_size, (args.batch_size, seq_len), device=device)

            base_stats = measure_model_latency(
                lambda x: baseline(x), ids, device=device, warmup=args.warmup, runs=args.runs
            )

            telem_holder: Dict[str, float] = {}

            def run_viesi(x: torch.Tensor):
                out = viesi(x)
                telem_holder["avg_loops"] = float(out.avg_loops.cpu()) if out.avg_loops is not None else 0.0
                telem_holder["early_exit_rate"] = (
                    float(out.early_exit_rate.cpu()) if out.early_exit_rate is not None else 0.0
                )
                telem_holder["mod_skip_rate"] = (
                    float(out.mod_skip_rate.cpu()) if out.mod_skip_rate is not None else 0.0
                )
                telem_holder["verifier_loss"] = (
                    float(out.verifier_loss.cpu()) if out.verifier_loss is not None else 0.0
                )
                return out.logits

            viesi_stats = measure_model_latency(
                run_viesi, ids, device=device, warmup=args.warmup, runs=args.runs
            )
            viesi_stats.update(telem_holder)

            results["benchmarks"].append(
                {
                    "seq_len": seq_len,
                    "batch_size": args.batch_size,
                    "baseline": base_stats,
                    "viesi": viesi_stats,
                }
            )

    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# VIESI Final Benchmark Report",
        "",
        f"- **Profile:** `{results['config_profile']}`",
        f"- **Device:** `{results['hardware']['gpu_name']}` (`{results['hardware']['device']}`)",
        f"- **PyTorch:** `{results['hardware']['torch_version']}`",
        "",
        "| Seq Len | Baseline Mean (ms) | VIESI Mean (ms) | VIESI p95 (ms) | VIESI tok/s | Peak VRAM (MB) | Avg Loops | Early Exit | MoD Skip |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["benchmarks"]:
        b = row["baseline"]
        v = row["viesi"]
        lines.append(
            f"| {row['seq_len']} | {b['mean_ms']:.2f} | {v['mean_ms']:.2f} | "
            f"{v['p95_ms']:.2f} | {v['tokens_per_sec']:.1f} | {v['peak_vram_mb']:.1f} | "
            f"{v.get('avg_loops', 0.0):.2f} | {v.get('early_exit_rate', 0.0):.2f} | "
            f"{v.get('mod_skip_rate', 0.0):.2f} |"
        )

    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
