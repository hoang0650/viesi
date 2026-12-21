"""Stream a trusted VIESI training checkpoint or save_core directory to native GGUF v1.

Requires gguf==0.19.0. Custom tensor names and metadata require this reader.
Q8_0 is a storage option. The reference CPU reader expands matrices to FP32.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter

import gguf
import numpy as np
import torch

from scripts.llama3_to_viesi.common import read_config
from .sanity_eval_viesi import resolve_checkpoint, validate_state
from viesi import ViesiConfig, ViesiModel
from viesi.model.bitlinear import BitLinear


Q = gguf.GGMLQuantizationType
FORMATS = {"f32": gguf.LlamaFileType.ALL_F32, "bf16": gguf.LlamaFileType.MOSTLY_BF16,
           "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}
BLOCK = 1 << 20


def _skeleton(config):
    with torch.device("meta"):
        model = ViesiModel(config)
    return model


def _layout(tensor, fmt):
    if not tensor.is_floating_point():
        raise ValueError("Expected a floating-point VIESI checkpoint")
    # Keep convolution kernels, norms, poles, gates and biases in FP32.
    kind = Q.F32
    if fmt != "f32" and tensor.ndim == 2:
        kind = Q.Q8_0 if fmt == "q8_0" and tensor.shape[-1] % 32 == 0 else Q.BF16
    group, size = gguf.GGML_QUANT_SIZES[kind]
    return kind, tensor.numel() // group * size


def estimate(config, fmt):
    return _sizes(_skeleton(config).state_dict(), fmt)


def _sizes(state, fmt):
    layout = [_layout(t, fmt) for t in state.values()]
    return dict(format=fmt, tensors=len(state), elements=sum(t.numel() for t in state.values()),
                types=dict(Counter(k.name for k, _ in layout)),
                tensor_bytes=sum(n for _, n in layout), largest_tensor_bytes=max(n for _, n in layout))


def _source(path, config_dir):
    path, step = resolve_checkpoint(Path(path))
    if not (path / ".metadata").is_file():
        config = read_config(path)
        values = torch.load(path / "viesi_weights.pt", weights_only=True, mmap=True, map_location="cpu")
        expected = _skeleton(config).state_dict()
        validate_state(expected, values)
        return config, expected, "native", None, values.pop

    from torch.distributed import checkpoint as dcp
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    cfg_dir = path if (path / "viesi_config.json").is_file() else path.parent
    if config_dir and (cfg_dir / "viesi_config.json").is_file() and read_config(config_dir) != read_config(cfg_dir):
        raise ValueError("Refusing to override the DCP architecture")
    config = read_config(config_dir or cfg_dir)
    reader = dcp.FileSystemReader(path)
    metadata = reader.read_metadata()
    if not isinstance(metadata.planner_data, dict):
        raise ValueError("Missing DCP planner data")
    specs = {}
    for flat, parts in metadata.planner_data.items():
        if not parts or parts[0] != "model":
            continue
        spec = metadata.state_dict_metadata[flat]
        if (len(parts) != 2 or not parts[1].startswith("core.")
                or not isinstance(spec, TensorStorageMetadata) or parts[1][5:] in specs):
            raise ValueError(f"Invalid DCP model entry {parts}")
        specs[parts[1][5:]] = torch.empty(spec.size, dtype=spec.properties.dtype, device="meta")
    expected = _skeleton(config).state_dict()
    validate_state(expected, specs)
    reader.set_up_storage_reader(metadata, is_coordinator=True)

    def read(name):
        # One destination at a time. Reuse the metadata and let the DCP planner
        # reassemble shards without allocating teacher or optimizer tensors.
        # A hole in a corrupt shard map must never export uninitialized memory.
        value = torch.full_like(specs[name], float("nan"), device="cpu")
        planner = dcp.DefaultLoadPlanner(allow_partial_load=False)
        planner.set_up_planner({"model": {"core." + name: value}}, metadata, is_coordinator=True)
        plan = reader.prepare_local_plan(planner.create_local_plan())
        if sum(math.prod(item.lengths) for item in plan.items) != value.numel():
            raise ValueError(f"Incomplete DCP storage for {name}")
        reader.read_data(planner.finish_plan(plan), planner).wait()
        return value

    match = re.fullmatch(r"step_(\d+)", path.name)
    return config, expected, "dcp", step or (int(match[1]) if match else None), read


def _finite(x, name):
    for chunk in x.reshape(-1).split(BLOCK):
        if not torch.isfinite(chunk).all():
            raise ValueError(f"Non-finite values in {name}")


def _encode(value, name, kind):
    _finite(value, name)
    if kind == Q.F32:
        result = value.float()
        if value.dtype == torch.float64:
            _finite(result, name)
        return result.numpy()
    if kind == Q.BF16:
        result = value.bfloat16()
        if result is not value:
            _finite(result, name)
        return result.view(torch.uint16).numpy()
    # Q8_0 scales are local to 32 values. A single flat row avoids Python
    # dispatch for thousands of tiny row groups in gguf.quantize.
    packed = gguf.quantize(value.float().numpy(), Q.Q8_0).reshape(-1, 34)
    if not np.isfinite(packed[:, :2].view(np.float16)).all():
        raise ValueError(f"Non-finite Q8_0 scale in {name}")
    return packed


def _write_tensor(stream, name, spec, value, fmt):
    kind, size = _layout(spec, fmt)
    start = stream.tell()
    for chunk in value.contiguous().view(-1).split(BLOCK):
        stream.write(memoryview(_encode(chunk, name, kind)).cast("B"))
    if stream.tell() - start != size:
        raise ValueError(f"Incorrect payload size for {name}")


@torch.no_grad()
def convert(source, output, fmt="bf16", *, tokenizer=None, config_dir=None):
    start = perf_counter()
    output = Path(output)
    if output.suffix.lower() != ".gguf" or fmt not in FORMATS:
        raise ValueError("Expected .gguf output and a supported storage format")
    if output.exists():
        raise FileExistsError(output)
    if sys.byteorder != "little":
        raise ValueError("The native streaming writer requires a little-endian host")
    config, state, origin, step, read = _source(source, config_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as root:
        tmp = Path(root) / output.name
        writer = gguf.GGUFWriter(tmp, "viesi")
        writer.add_uint32("viesi.schema", 1)
        writer.add_string("viesi.config", json.dumps(config.to_dict(), separators=(",", ":")))
        writer.add_string("viesi.storage", fmt)
        writer.add_string("viesi.source", origin)
        if step is not None:
            writer.add_uint64("viesi.step", step)
        writer.add_embedding_length(config.hidden_dim)
        writer.add_block_count(config.num_layers)
        writer.add_head_count(config.num_heads)
        writer.add_file_type(FORMATS[fmt])
        if fmt == "q8_0":
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        if tokenizer:
            text = Path(tokenizer).read_text(encoding="utf-8")
            if not isinstance(json.loads(text).get("model"), dict):
                raise ValueError("Expected a tokenizer.json file")
            writer.add_string("viesi.tokenizer_json", text)
        for name, spec in state.items():
            kind, size = _layout(spec, fmt)
            writer.add_tensor_info(name, spec.shape, np.dtype(np.float32), size, raw_dtype=kind)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
        finally:
            writer.close()
        # One standard aligned payload per header entry. Stream even a large
        # embedding in blocks, without keeping a second full encoded tensor.
        with tmp.open("ab") as stream:
            writer.write_padding(stream, stream.tell())
            for name, spec in state.items():
                _write_tensor(stream, name, spec, read(name), fmt)
                writer.write_padding(stream, stream.tell())
        # Publish only the completed file. Never overwrite a concurrent export.
        if sys.platform == "win32":
            tmp.rename(output)
        else:
            output.hardlink_to(tmp)
    return dict(**_sizes(state, fmt), source=origin, step=step,
                file_bytes=output.stat().st_size, seconds=perf_counter() - start)


def _decode(item):
    if item.tensor_type == Q.F32:
        return torch.from_numpy(item.data)
    shape = tuple(map(int, reversed(item.shape)))
    if item.tensor_type == Q.BF16:
        return torch.from_numpy(item.data.view(np.uint16)).view(torch.bfloat16).reshape(shape).float()
    raw = item.data.reshape(-1, 34)
    result = np.empty((len(raw), 32), dtype=np.float32)
    for i in range(0, len(raw), BLOCK // 32):
        sl = slice(i, i + BLOCK // 32)
        result[sl] = gguf.dequantize(raw[sl].reshape(-1), Q.Q8_0).reshape(-1, 32)
    return torch.from_numpy(result).reshape(shape)


def load_gguf(path):
    reader = gguf.GGUFReader(path, mode="c")
    def field(key):
        return reader.fields[key].contents() if key in reader.fields else None
    if field("general.architecture") != "viesi" or field("viesi.schema") != 1:
        raise ValueError("Expected native VIESI GGUF schema 1")
    fmt = field("viesi.storage")
    if fmt not in FORMATS:
        raise ValueError("Unsupported VIESI storage")
    cfg = ViesiConfig.from_dict(json.loads(field("viesi.config")))
    model = _skeleton(cfg)
    expected = model.state_dict()
    state = {}
    if len(reader.tensors) != len(expected) or {x.name for x in reader.tensors} != set(expected):
        raise ValueError("GGUF tensor keys mismatch")
    end = reader.data_offset
    for item in sorted(reader.tensors, key=lambda t: t.data_offset):
        if item.data_offset < end or item.data_offset % reader.alignment:
            raise ValueError("Overlapping or unaligned GGUF tensor payloads")
        end = item.data_offset + item.n_bytes
    for item in reader.tensors:
        spec = expected[item.name]
        if tuple(reversed(item.shape)) != tuple(spec.shape) or _layout(spec, fmt) != (item.tensor_type, item.n_bytes):
            raise ValueError(f"GGUF shape or dtype mismatch for {item.name}")
        state[item.name] = _decode(item)
        _finite(state[item.name], item.name)
    model.load_state_dict(state, strict=True, assign=True)
    for layer in model.modules():
        if isinstance(layer, BitLinear):
            # Derived runtime caches are intentionally absent from state_dict.
            layer.packed_weight = torch.empty(0, dtype=torch.uint8)
            layer.weight_scale = torch.ones(1, dtype=torch.float32)
    if any(b.is_meta for b in model.buffers()):
        raise ValueError("Uninitialized nonpersistent VIESI buffer")
    return model.eval(), dict(format=fmt, step=field("viesi.step"), tensors=len(state),
                              embedded_tokenizer="viesi.tokenizer_json" in reader.fields)


@torch.inference_mode()
def verify(path, ids=(1, 2, 3)):
    start = perf_counter()
    model, info = load_gguf(path)
    if not ids or not all(0 <= i < model.config.vocab_size for i in ids):
        raise ValueError("Invalid input token IDs")
    out = model.prefill(torch.tensor([ids]))
    tokens = []
    for step in range(2):
        _finite(out.logits, "logits")
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        if step == 0:
            out = model.decode_one_token(token, out.cache)
    return dict(**info, token_ids=tokens, load_and_generate_seconds=perf_counter() - start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("convert")
    export.add_argument("source", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--format", choices=FORMATS, default="bf16")
    export.add_argument("--config-dir", type=Path)
    export.add_argument("--tokenizer", type=Path, help="Optional local tokenizer.json to embed")
    check = commands.add_parser("verify")
    check.add_argument("file", type=Path)
    check.add_argument("--ids", nargs="+", type=int, default=[1, 2, 3])
    commands.add_parser("estimate-8b", help="Meta tensor sizes only, excludes metadata and padding")
    args = parser.parse_args(argv)
    if args.command == "convert":
        result = convert(args.source, args.output, args.format, tokenizer=args.tokenizer, config_dir=args.config_dir)
    elif args.command == "verify":
        result = verify(args.file, args.ids)
    else:
        from .transplant_qwen3 import config_36
        result = [estimate(config_36(), fmt) for fmt in FORMATS]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
