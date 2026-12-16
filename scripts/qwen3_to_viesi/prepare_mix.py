"""Create a private, deterministic EOS-packed stream with exact source quotas."""
import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np

SOURCES = (
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),
    ("nvidia/OpenMathInstruct-2", None, "train"),
    ("bigcode/starcoderdata", None, "train"),
)
SOURCE_NAMES = ("general", "math", "code")


def adapt(row, kind):
    if kind == "math":
        question, answer = row.get("problem"), row.get("generated_solution")
        if not isinstance(question, str) or not isinstance(answer, str):
            return None
        if not question.strip() or not answer.strip():
            return None
        return f"Problem:\n{question.strip()}\n\nSolution:\n{answer.strip()}"
    value = row.get("text" if kind == "general" else "content")
    return value if isinstance(value, str) and value.strip() else None


def packed_rows(rows, kind, tokenizer, block):
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Packing requires an EOS token")
    pending = []
    texts = (text for row in rows if (text := adapt(row, kind)) is not None)
    while batch := list(itertools.islice(texts, 64)):
        for ids in tokenizer(batch, add_special_tokens=False, verbose=False)["input_ids"]:
            if not ids:
                continue
            pending.extend(ids)
            if ids[-1] != eos:
                pending.append(eos)
            end = len(pending) // block * block
            for i in range(0, end, block):
                yield np.asarray(pending[i:i + block], dtype="<u4")
            pending = pending[end:]


def bin_blocks(path, block, vocab):
    data = np.memmap(path, mode="r", dtype="<u4")
    for i in range(0, len(data) // block * block, block):
        piece = data[i:i + block]
        if int(piece.max()) >= vocab:
            raise ValueError("Packed general file contains an out-of-vocabulary token")
        yield piece


def token_quotas(blocks, weights):
    if any(x < 0 for x in weights) or sum(weights) != 100:
        raise ValueError("Source weights must be nonnegative integers summing to 100")
    counts = [blocks * w // 100 for w in weights]
    order = sorted(range(len(weights)), key=lambda i: (blocks * weights[i] % 100, -i), reverse=True)
    for i in order[:blocks - sum(counts)]:
        counts[i] += 1
    if any(weight and not count for weight, count in zip(weights, counts)):
        raise ValueError("Token budget is too small to include all requested sources")
    return counts


def write_mix(path, streams, *, tokens, block, weights, provenance):
    if block < 1 or tokens < block or tokens % block:
        raise ValueError("--tokens must be a positive multiple of --block-size")
    path = Path(path)
    manifest = path.with_suffix(".manifest.json")
    stage = path.with_suffix(path.suffix + ".partial")
    if path.exists() or manifest.exists():
        raise FileExistsError(path)
    counts = token_quotas(tokens // block, weights)
    used = [0] * len(counts)
    digest = hashlib.sha256()
    with stage.open("xb") as out:
        for _ in range(sum(counts)):
            # Select the next least-complete stream relative to its own quota.
            i = min((j for j in range(len(counts)) if used[j] < counts[j]),
                    key=lambda j: (used[j] / counts[j], j))
            piece = next(streams[i], None)
            if piece is None:
                raise ValueError(f"{SOURCE_NAMES[i]} exhausted at {used[i] * block} tokens")
            if len(piece) != block:
                raise ValueError(f"{SOURCE_NAMES[i]} produced a short block")
            raw = np.asarray(piece, dtype="<u4").tobytes()
            out.write(raw)
            digest.update(raw)
            used[i] += 1
    record = {"format": "uint32-le", "tokens": tokens, "block_size": block,
              "sources": dict(zip(SOURCE_NAMES, (n * block for n in used))),
              "sha256": digest.hexdigest(), "provenance": provenance}
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    stage.replace(path)
    temp.replace(manifest)
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--tokens", required=True, type=int)
    p.add_argument("--block-size", default=8192, type=int)
    p.add_argument("--weights", nargs=3, default=[50, 35, 15], type=int,
                   metavar=("GENERAL", "MATH", "CODE"))
    p.add_argument("--teacher-revision", required=True)
    p.add_argument("--fineweb-revision")
    p.add_argument("--general-bin", type=Path)
    p.add_argument("--openmath-revision")
    p.add_argument("--starcoder-revision")
    p.add_argument("--code-data-dir", default="python")
    p.add_argument("--allow-gated-code", action="store_true",
                   help="Only after you have accepted the dataset terms on HF")
    p.add_argument("--seed", default=3816, type=int)
    args = p.parse_args(argv)
    if args.block_size < 1 or args.tokens < 1 or args.tokens % args.block_size:
        p.error("Use a positive token count divisible by block size")
    if args.output.suffix != ".bin":
        p.error("--output must have a .bin extension")
    token_quotas(args.tokens // args.block_size, args.weights)
    if args.weights[2] and not args.allow_gated_code:
        p.error("StarCoderData is gated; confirm access and terms with --allow-gated-code, or give code weight 0")
    revisions = (args.fineweb_revision, args.openmath_revision, args.starcoder_revision)
    for i, (weight, revision) in enumerate(zip(args.weights, revisions)):
        if weight and not (i == 0 and args.general_bin) and not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
            p.error(f"Pin a full dataset commit SHA for {SOURCE_NAMES[i]}")
    if not re.fullmatch(r"[a-f0-9]{40}", args.teacher_revision):
        p.error("Pin the full Qwen3 teacher commit SHA")

    from datasets import load_dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=args.teacher_revision)
    streams, provenance = [], {"teacher_revision": args.teacher_revision, "seed": args.seed}
    for i, ((repo, config, split), kind, weight, revision) in enumerate(
        zip(SOURCES, SOURCE_NAMES, args.weights, revisions)
    ):
        if not weight:
            streams.append(iter(()))
            continue
        if i == 0 and args.general_bin:
            streams.append(bin_blocks(args.general_bin, args.block_size, len(tokenizer)))
            digest = hashlib.sha256()
            with args.general_bin.open("rb") as f:
                while chunk := f.read(8 * 2**20):
                    digest.update(chunk)
            provenance[kind] = {"local_bin": args.general_bin.name, "source_sha256": digest.hexdigest()}
            continue
        kwargs = {"data_dir": args.code_data_dir, "token": True} if i == 2 else {}
        source = load_dataset(repo, config, split=split, revision=revision, streaming=True, **kwargs)
        streams.append(packed_rows(source.shuffle(seed=args.seed + i, buffer_size=1024),
                                  kind, tokenizer, args.block_size))
        provenance[kind] = {"repo": repo, "config": config, "split": split, "revision": revision,
                            **({"data_dir": args.code_data_dir} if i == 2 else {})}
    print(json.dumps(write_mix(args.output, streams, tokens=args.tokens, block=args.block_size,
                               weights=args.weights, provenance=provenance), indent=2))


if __name__ == "__main__":
    main()
