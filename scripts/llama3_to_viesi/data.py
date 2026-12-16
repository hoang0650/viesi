"""Repeatable starter samples and deterministic rank-sharded streaming."""
import json
from pathlib import Path


def rows(path=None, hf=None, revision=None, subset=None, split="train"):
    if path is not None:
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif hf:
        if not revision:
            raise ValueError("Pin the dataset revision")
        from datasets import load_dataset
        yield from load_dataset(hf, subset, revision=revision, split=split, streaming=True)
    else:
        raise ValueError("Supply local JSONL or a pinned streaming dataset")


def encode_text(tokenizer, row):
    if "text" in row:
        return tokenizer.encode(row["text"], add_special_tokens=False)
    if "messages" in row:
        return tokenizer.apply_chat_template(row["messages"], tokenize=True)
    raise ValueError("Input row must contain text or messages")


def packed_batches(args, tokenizer, rank, world):
    """Read in corpus order, assign complete packed samples round-robin."""
    if args.data and args.data.suffix == ".bin":
        import numpy as np
        if args.data.stat().st_size % 4:
            raise ValueError("Expected a headerless little-endian uint32 .bin file")
        raw = np.memmap(args.data, dtype="<u4", mode="r")
        for index in range(rank, len(raw) // args.seq_len, world):
            ids = raw[index * args.seq_len:(index + 1) * args.seq_len].tolist()
            if max(ids) >= len(tokenizer):
                raise ValueError("Token outside tokenizer vocabulary in .bin")
            yield ids, ids
        return
    buf = []
    idx = 0
    for row in rows(args.data, args.hf_data, args.data_revision, args.data_config, args.data_split):
        ids = encode_text(tokenizer, row)
        if tokenizer.eos_token_id is not None and (not ids or ids[-1] != tokenizer.eos_token_id):
            ids.append(tokenizer.eos_token_id)
        buf.extend(ids)
        cursor = 0
        while len(buf) - cursor >= args.seq_len:
            if idx % world == rank:
                example = buf[cursor:cursor + args.seq_len]
                yield example, example
            cursor += args.seq_len
            idx += 1
        buf = buf[cursor:]
