"""Measure native GGUF export and numerical drift on one untrained CPU model."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from scripts.llama3_to_viesi.common import make_config, save_core
from scripts.qwen3_to_viesi.native_gguf import convert, estimate, load_gguf
from scripts.qwen3_to_viesi.transplant_qwen3 import config_36
from viesi import ViesiModel
from viesi.model.mamba2_block import reset_ssm_backend_cache


FORMATS = ("f32", "bf16", "q8_0")
PROMPTS, LENGTH, STEPS = 16, 64, 8


@torch.inference_mode()
def _decode(model, prompt, reference_tokens=None):
    """Return next-token logits on matched prefixes or an independent greedy rollout."""
    out = model.prefill(prompt)
    rows = []
    for step in range(STEPS):
        rows.append(out.logits[:, -1])
        if step + 1 < STEPS:
            token = (rows[-1].argmax(-1, keepdim=True) if reference_tokens is None
                     else reference_tokens[:, step:step + 1])
            out = model.decode_one_token(token, out.cache)
    logits = torch.stack(rows, dim=1)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits during GGUF comparison")
    return logits


def _compare(path, fmt, prompt, ref):
    loaded, info = load_gguf(path)
    if info["format"] != fmt:
        raise ValueError("Unexpected native GGUF format")
    tokens = ref.argmax(-1)
    aligned = _decode(loaded, prompt, tokens)
    generated = _decode(loaded, prompt).argmax(-1)
    if fmt == "f32" and (not torch.equal(aligned, ref) or not torch.equal(generated, tokens)):
        raise ValueError("FP32 round trip changed predictions")
    error = (aligned - ref).abs()
    return dict(logits_max_abs=error.max().item(), logits_mean_abs=error.mean().item(),
                aligned_top1_matches=(aligned.argmax(-1) == tokens).sum().item(),
                greedy_top1_matches=(generated == tokens).sum().item(),
                predictions=tokens.numel())


def run(seed=73):
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    reset_ssm_backend_cache()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = make_config(vocab=1024, hidden=128, layers=4, intermediate=384, heads=4,
                      latent=32, interval=2, global_layers=(3,), qk_norm=True)
    cfg.sliding_window = 32
    model = ViesiModel(cfg).float().eval()
    input_bytes = sum(t.nbytes for t in model.state_dict().values())
    prompt = torch.randint(cfg.vocab_size, (PROMPTS, LENGTH), generator=torch.Generator().manual_seed(seed + 1))
    ref = _decode(model, prompt)
    elapsed = {fmt: [] for fmt in FORMATS}
    reports, rows = {}, []
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
        source = Path(tmp) / "source"
        save_core(model, source)
        # One warmup per format, then rotate order across three measured rounds.
        for trial in range(4):
            offset = trial % len(FORMATS)
            for fmt in FORMATS[offset:] + FORMATS[:offset]:
                path = Path(tmp) / f"{fmt}-{trial}.gguf"
                start = perf_counter()
                reports[fmt] = convert(source, path, fmt)
                seconds = perf_counter() - start
                if trial:
                    elapsed[fmt].append(seconds)
        for fmt in FORMATS:
            report = reports[fmt]
            seconds = median(elapsed[fmt])
            drift = _compare(Path(tmp) / f"{fmt}-3.gguf", fmt, prompt, ref)
            rows.append(dict(format=fmt, file_bytes=report["file_bytes"], tensor_bytes=report["tensor_bytes"],
                             types=report["types"], export_seconds_median=seconds,
                             input_fp32_mib_per_second=input_bytes / (2**20 * seconds),
                             output_file_mib_per_second=report["file_bytes"] / (2**20 * seconds), **drift))

    return dict(
        scope="Untrained CPU numerical drift only. Independent greedy and FP32-prefix-aligned top-1 counts.",
        timing="Median wall time of three convert calls per format after one warmup each. No tokenizer.",
        rates="FP32 input tensor MiB and complete output file MiB divided by median export time.",
        device="cpu", threads=torch.get_num_threads(), machine=platform.machine(), seed=seed,
        torch_version=torch.__version__, gguf_version=version("gguf"), prompts=PROMPTS,
        prompt_length=LENGTH, greedy_steps=STEPS, fp32_tensor_bytes=input_bytes,
        parameters=sum(p.numel() for p in model.parameters()), model=cfg.to_dict()["model"], rows=rows,
        estimate_scope="8B meta tensor storage only. Excludes padding, metadata, tokenizer and runtime memory.",
        estimates_8b=[estimate(config_36(), fmt) for fmt in FORMATS],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args(argv)
    result = run(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
