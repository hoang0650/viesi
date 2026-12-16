"""Deterministic Stage-2 direct passkey and MQAR supervision for packed documents."""
from __future__ import annotations

import itertools
import math
from pathlib import Path
import random

from .long_context_data import IGNORE, _document_blocks, _encode


def needle_kind(index, seed):
    """Exact mixture per 20 global examples, independent of rank count."""
    group, offset = divmod(index, 20)
    kinds = ["document"] * 10 + ["passkey"] * 5 + ["mqar"] * 5
    random.Random(f"stage2-needle-v1:mix:{seed}:{group}").shuffle(kinds)
    return kinds[offset]


def _validate_weight(weight):
    if not math.isfinite(weight) or weight < 1:
        raise ValueError("needle_loss_weight must be finite and at least 1")


def format_needle(tokenizer, filler, kind, rng, *, needle_loss_weight=8.0):
    """Return fixed-length IDs, destination labels and destination token weights.

    The caller shifts labels and weights by one for causal LM supervision.
    Planted records remain visible as context but are not prediction targets.
    """
    _validate_weight(needle_loss_weight)
    if tokenizer.eos_token_id is None:
        raise ValueError("Synthetic retrieval samples require a tokenizer EOS")
    if kind == "passkey":
        code = str(rng.randrange(1000000, 10000000))
        record, question = rng.choice((
            ("\nInventory ledger: verification number {code}.\n",
             "\nReturn only the inventory verification number."),
            ("\nParcel log: dispatch confirmation {code}.\n",
             "\nWrite only the dispatch confirmation from the parcel log."),
            ("\nSurvey registry: validation PIN {code}.\n",
             "\nGive the validation PIN in digits only."),
        ))
        records, answer = [record.format(code=code)], code
    elif kind == "mqar":
        keys = [f"R{i}" for i in rng.sample(range(1000, 10000), 8)]
        values = rng.sample(range(1000000, 10000000), 8)
        requested = rng.sample(range(8), rng.choice((2, 3, 4)))
        records = [f"\nIndex entry {key}: {value}.\n" for key, value in zip(keys, values)]
        question = "\nReturn the indexed numbers in this order: " + " ".join(keys[i] for i in requested)
        answer = " ".join(str(values[i]) for i in requested)
    else:
        raise ValueError(f"Unknown needle task {kind!r}")

    records = [_encode(tokenizer, text) for text in records]
    query = _encode(tokenizer, question + "\nAnswer:")
    target = _encode(tokenizer, " " + answer)
    if not query or not target or not all(records):
        raise ValueError("Empty encoding in retrieval sample")
    target = target + [tokenizer.eos_token_id]
    room = len(filler) - sum(map(len, records)) - len(query) - len(target)
    if room <= 0:
        raise ValueError("Packed block is too short for a complete retrieval sample")

    if kind == "passkey":
        placements = [(round(room * rng.choice((10, 30, 50, 70, 90)) / 100), 0)]
    else:
        placements = sorted((rng.randint(0, room), i) for i in range(len(records)))
    context, previous = [], 0
    for at, i in placements:
        context.extend(filler[previous:at])
        context.extend(records[i])
        previous = at
    context.extend(filler[previous:room])

    ids = context + query + target
    labels = [IGNORE] * len(context) + query + target
    weights = [0.0] * len(context) + [1.0] * len(query) + [float(needle_loss_weight)] * len(target)
    return ids, labels, weights


def mix_needles(tokenizer, packed_pairs, *, rank=0, world=1, seed=42, needle_loss_weight=8.0):
    """Transform complete round-robin rank-sharded packed examples.

    Non-retrieval examples preserve their original IDs and labels. The mix
    seed uses the global example index, so restoring a rank's consumed count
    replays the same examples and no holdout data is consulted.
    """
    _validate_weight(needle_loss_weight)
    if not 0 <= rank < world:
        raise ValueError("Expected valid rank/world")
    for index, (ids, labels) in zip(itertools.count(rank, world), packed_pairs):
        kind = needle_kind(index, seed)
        if kind == "document":
            yield ids, labels, [float(label != IGNORE) for label in labels]
        else:
            rng = random.Random(f"stage2-needle-v1:train:{seed}:{index}")
            yield format_needle(tokenizer, ids, kind, rng, needle_loss_weight=needle_loss_weight)


def needle_batches(tokenizer, data, seq_len, *, rank=0, world=1, seed=42, needle_loss_weight=8.0):
    """Standalone local corpus adapter; Stage 2 can wrap its own packed_pairs."""
    if seq_len < 2 or not 0 <= rank < world:
        raise ValueError("Expected valid rank/world and a positive context")
    pairs = ((block, block) for block in _document_blocks(tokenizer, Path(data), seq_len, rank, world))
    yield from mix_needles(tokenizer, pairs, rank=rank, world=world, seed=seed,
                           needle_loss_weight=needle_loss_weight)
