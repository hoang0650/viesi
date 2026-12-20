"""Frozen theatre registers expanded to 4,096 Qwen3 tokens, with no model or network."""
from hashlib import sha256
from pathlib import Path
from random import Random

import torch

from benchmarks import mla_four_confirmation as theatre, mla_similar_keys as similar_keys
from viesi.model.ngram_memory import NGramMemory


# Qwen/Qwen3-8B, revision b968826d9c46dd6066d109eabc6255188de91218.
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
LENGTH = 4096


def load_tokenizer(path):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Unexpected Qwen3-8B tokenizer.json SHA256")
    from tokenizers import Tokenizer

    return Tokenizer.from_buffer(data)


def four_record_case(tok, trial: int, similar: bool) -> tuple[list[list[int]], tuple[str, ...]]:
    """Keep every record at its original byte offset, now measured in tokens."""
    source = similar_keys if similar else theatre
    raw, codes = source.four_record_case(LENGTH, trial)
    # Each frozen register has four gap/record pairs and one final gap.
    rows = [bytes(ids).decode("ascii").splitlines(keepends=True) for ids in raw]
    rng = Random(f"subword-theatre:{similar}:{trial}")

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    sentences = [encode(line + "\n") for line in theatre._LINES]

    def fill(size):
        # Sentence widths cover 4..9 tokens, so any remainder >= 4 fits.
        out = []
        while size:
            line = rng.choice([s for s in sentences if len(s) == size or len(s) <= size - 4])
            out.extend(line)
            size -= len(line)
        return out

    body = []
    offset = 0
    for gap, record in zip(rows[0][:8:2], rows[0][1:8:2], strict=True):
        offset += len(gap)
        body.extend(encode(gap))
        body.extend(fill(offset - len(body)))
        body.extend(encode(record))
        offset += len(record)

    # Compensate for the queried name's width before the original final gap.
    # The last 36 tokens of background remain identical for all four reads.
    questions = [encode("".join(row[9:])) for row in rows]
    gap = encode(rows[0][8])
    tails = [encode(f"The stage was {modifier}quiet.\n") for modifier in ("", "very ", "still very ")]
    longest = max(map(len, questions))
    body.extend(fill(LENGTH - len(body) - len(gap) - len(tails[0]) - longest))
    prompts = [body + tails[longest - len(q)] + gap + q for q in questions]
    for ids in prompts:
        if len(ids) != LENGTH or encode(tok.decode(ids)) != ids:
            raise ValueError("Invalid Qwen3 prompt length or BPE round trip")
    return prompts, codes


def coverage(tok, similar: bool, options: dict) -> dict:
    """Count prompts with positive prior bias at source digit one, before decoding."""
    memory = NGramMemory(**options)
    totals = dict(prompts=0, active_target=0, active_rival=0, isolated_target=0)
    for trial in range(theatre.TRIALS):
        prompts, codes = four_record_case(tok, trial, similar)
        # All record positions are shared. Score positions, even for equal first digits.
        text = tok.decode(prompts[0])
        encoded = tok.encode(text, add_special_tokens=False)
        positions = [encoded.char_to_token(text.index(code)) for code in codes]
        ctx = memory.prepare(torch.tensor(prompts), None, 1)
        active = ctx.bias(LENGTH - 1, 1, 0, LENGTH)[:, 0, 0, positions] > 0
        target = active.diagonal()
        rival = active.sum(1) > target.long()
        totals["prompts"] += len(prompts)
        totals["active_target"] += target.sum().item()
        totals["active_rival"] += rival.sum().item()
        totals["isolated_target"] += (target & ~rival).sum().item()
    return totals
