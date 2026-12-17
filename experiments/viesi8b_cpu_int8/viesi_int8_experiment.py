"""Offline VIESI weight-only INT8 experiment. Not a llama.cpp GGUF."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import resource
import warnings

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from viesi import ViesiConfig, ViesiModel
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja")
from transformers import AutoTokenizer

def quant_rows(w):
    x = w.float()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite weight")
    scale = (x.abs().amax(1) / 127).clamp_min(torch.finfo(torch.float32).tiny)
    return (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale

class Int8Linear(nn.Module):
    def __init__(self, q, scale, bias):
        super().__init__()
        if q.dtype != torch.int8 or q.ndim != 2 or scale.shape != (q.shape[0],):
            raise ValueError("Invalid INT8 tensors")
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
    def forward(self, x):
        # Portable fallback. Never materialize the whole BF16 matrix.
        return torch.cat([
            F.linear(x, (self.q[i:i+1024].to(torch.float32) *
                         self.scale[i:i+1024, None]).to(x.dtype),
                     None if self.bias is None else self.bias[i:i+1024])
            for i in range(0, self.q.shape[0], 1024)
        ], dim=-1)

def schema(reader):
    def field(k):
        return reader.get_field(k).contents()
    if field("general.architecture") != "viesi" or field("viesi.native_version") != 1:
        raise ValueError("Expected native VIESI GGUF v1")
    payload = field("viesi.tokenizer_files")
    if hashlib.sha256(payload.encode()).hexdigest() != field("viesi.tokenizer_sha256"):
        raise ValueError("Invalid tokenizer hash")
    files = json.loads(payload)
    if set(files) - set(TOKENIZER_FILES) or not {"tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("Invalid tokenizer file set")
    config = json.loads(field("viesi.viesi_config"))
    with torch.device("meta"):
        model = ViesiModel(ViesiConfig.from_dict(config))
    return model, config, files

def convert(source, output):
    reader = gguf.GGUFReader(source, mode="r")
    model, config, files = schema(reader)
    source_tensors = {t.name: t for t in reader.tensors}
    spec = model.state_dict()
    if set(spec) != set(source_tensors) or len(source_tensors) != len(reader.tensors):
        raise ValueError("Source must match model state exactly")
    linears = {name + ".weight" for name, m in model.named_modules() if type(m) is nn.Linear}
    # Keep MLA KV reductions and every accumulator, norm, and embedding unchanged.
    targets = set(k for k in linears if k.endswith((".in_proj.weight", ".out_proj.weight",
                      ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight",
                      ".w1.weight", ".w2.weight", ".w3.weight", "lm_head.weight")))
    if not targets:
        raise ValueError("No eligible projections")
    output.mkdir(parents=False, exist_ok=False)
    entries = {}
    for i, (key, t) in enumerate(source_tensors.items()):
        # Conversion reads but never writes the read-only mapped input.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable.*")
            value = torch.from_numpy(t.data)
        if t.tensor_type.name == "BF16":
            value = value.view(torch.bfloat16).reshape(tuple(reversed(t.shape.tolist())))
        elif t.tensor_type.name not in {"F16", "F32", "I8", "I16", "I32", "I64"}:
            raise ValueError("Unsupported source dtype: " + t.tensor_type.name)
        if value.shape != spec[key].shape:
            raise ValueError("Shape mismatch: " + key)
        name = f"{i:04d}.pt"
        if key in targets:
            codes = torch.empty_like(value, dtype=torch.int8)
            scales = torch.empty(value.shape[0], dtype=torch.float32)
            for start in range(0, value.shape[0], 1024):
                end = start + 1024
                q, s = quant_rows(value[start:end])
                codes[start:end], scales[start:end] = q, s
            torch.save((codes, scales), output / name)
        else:
            # GGUF ndarray tensor views have their own storage, not the whole archive.
            torch.save(value, output / name)
        entries[key] = {"file": name, "int8": key in targets}
    (output / "manifest.json").write_text(json.dumps({"config": config, "tokenizer": files, "entries": entries}))
    return len(targets)

def load(output):
    manifest = json.loads((output / "manifest.json").read_text())
    with torch.device("meta"):
        model = ViesiModel(ViesiConfig.from_dict(manifest["config"]))
    spec = model.state_dict()
    entries = manifest["entries"]
    if set(spec) != set(entries):
        raise ValueError("Bundle does not match model")
    state, replacements = {}, {}
    for i, (key, e) in enumerate(entries.items()):
        if e["file"] != f"{i:04d}.pt":
            raise ValueError("Invalid weight member")
        tensor = torch.load(output / e["file"], map_location="cpu", mmap=True, weights_only=True)
        if e["int8"]:
            name = key.removesuffix(".weight")
            if type(model.get_submodule(name)) is not nn.Linear or tensor[0].shape != spec[key].shape:
                raise ValueError("Invalid projection")
            replacements[name] = tensor
        else:
            if tensor.shape != spec[key].shape:
                raise ValueError("Shape mismatch")
            state[key] = tensor
    for name, (q, scale) in replacements.items():
        parent, _, key = name.rpartition(".")
        setattr(model.get_submodule(parent), key, Int8Linear(q, scale, state.pop(name + ".bias", None)))
    # Quantized buffers are already attached. Compare every remaining expected key.
    allowed = {f"{n}.{suffix}" for n in replacements for suffix in ("q", "scale", "bias")}
    for key, value in model.state_dict().items():
        if key in allowed:
            state[key] = value
    model.load_state_dict(state, strict=True, assign=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, value in manifest["tokenizer"].items():
            if name not in TOKENIZER_FILES:
                raise ValueError("Invalid tokenizer member")
            (Path(tmp) / name).write_text(value, encoding="utf-8")
        tok = AutoTokenizer.from_pretrained(tmp, local_files_only=True, trust_remote_code=False)
    return model.eval(), tok

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    c = sub.add_parser("convert")
    c.add_argument("source", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--sha256", required=True)
    v = sub.add_parser("verify")
    v.add_argument("output", type=Path)
    v.add_argument("--prompt", required=True)
    v.add_argument("--new-tokens", type=int, default=8, choices=range(1,33))
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.op == "convert":
        with args.source.open("rb") as inp:
            if hashlib.file_digest(inp, "sha256").hexdigest() != args.sha256.lower():
                raise ValueError("Source hash mismatch")
        print("Quantized projections:", convert(args.source, args.output))
        return
    start = time.perf_counter()
    with torch.inference_mode():
        model, tok = load(args.output)
        x = torch.tensor([tok.encode(args.prompt, add_special_tokens=False)])
        if not 1 <= x.shape[1] <= 128:
            raise ValueError("Smoke prompt must have 1 to 128 tokens")
        rows = []
        run = time.perf_counter()
        for _ in range(args.new_tokens):
            logits = model(x, num_logits_to_keep=1).logits[0,-1,:len(tok)]
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite logits")
            ident = logits.argmax().item()
            rows.append(ident)
            x = torch.cat((x, x.new_tensor([[ident]])), -1)
        end = time.perf_counter()
    print(json.dumps({"answer": tok.decode(rows, skip_special_tokens=True),
          "token_ids": rows, "load_seconds": run-start,
          "generation_seconds_including_prefill_and_recompute":end-run,
          "linux_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},ensure_ascii=False))

if __name__ == "__main__":
    main()
