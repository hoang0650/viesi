"""Extend VIESI on packed documents/retrieval, then run answer-only long SFT."""
from __future__ import annotations

import argparse
from functools import partial
import itertools
import json
from pathlib import Path

import torch.nn.functional as F

from scripts.llama3_to_viesi.distill import logit_loss, train
from .distill_e2e import make_student, micro_batches, stage_parser, validate_stage
from .long_context_data import long_batches
from .recall_probe import require_gate
from .sequence_parallel import sequence_loss_scale, shard_batch

CONTEXTS = (8192, 32768, 131072, 524288, 1048576)
SFT_CONTEXTS = (65536, 131072, 262144, 524288)
RECALL_CONTEXTS = (4096, 8192, 32768)


def schedule(lengths, steps_per_stage):
    """Return (context, optimizer steps) pairs. One budget broadcasts to every stage."""
    if len(steps_per_stage) == 1:
        steps_per_stage = steps_per_stage * len(lengths)
    if (not lengths or any(a >= b for a, b in zip(lengths, lengths[1:]))
            or len(steps_per_stage) != len(lengths) or min(steps_per_stage) < 1):
        raise ValueError("Pass increasing lengths and one positive step count per stage")
    return tuple(zip(lengths, steps_per_stage))


def length_at(plan, step):
    if step < 1:
        raise ValueError("Steps start at one")
    for length, count in plan:
        if step <= count:
            return length
        step -= count
    raise ValueError("Step exceeds the curriculum")


def curriculum(args, tok, rank, world):
    # Ulysses partitions a single example across all ranks. Duplicating the
    # deterministic CPU stream avoids a broadcast of million-token Python lists.
    if args.sequence_parallel:
        rank, world = 0, 1
    for length, count in args.plan:
        pairs = long_batches(tok, args.data, length, rank=rank, world=world,
                             seed=args.seed + length, sft=args.sft,
                             recall_focus=getattr(args, "retrieval_4k_32k", False))
        yield from itertools.islice(micro_batches(pairs, args.micro_batch_size),
                                    count * args.grad_accum)


def context_loss(student, ids, labels, *, sequence_parallel, chunk):
    # Shift globally to keep the prediction at every sequence-shard boundary.
    aligned = F.pad(labels[:, 1:], (0, 1), value=-100)
    if sequence_parallel:
        ids, aligned = shard_batch(ids, aligned)
    hidden, _, _ = student(ids)
    # Use the same sparse path on all ranks, including ranks with no answers.
    # An empty rank still participates in the single sharded head call.
    loss = logit_loss(student, hidden, aligned, aligned=True, sparse=True, chunk=chunk)
    return loss * sequence_loss_scale(aligned) if sequence_parallel else loss


def check_source_gate(args):
    """Long SFT may follow a committed extension. Recheck its original 4K evidence."""
    source, evidence = args.dcp, args.gate_report
    if args.sft and (source.parent / "resume.json").is_file():
        marker = json.loads((source.parent / "resume.json").read_text(encoding="utf-8"))
        signature = json.loads(marker["signature"])
        if signature.get("stage") == "extension":
            if (marker.get("version") != 2
                    or source.name != f"step_{marker['progress']['step']:08d}"):
                raise ValueError("SFT requires the committed extension step")
            source = Path(signature["dcp"])
            if evidence is None and signature.get("gate_report") not in (None, "None"):
                evidence = Path(signature["gate_report"])
    return require_gate(evidence or source / "recall_gate_4k.json", source, args.require_4k_gate)


def main(argv=None):
    p = stage_parser(__doc__)
    p.add_argument("--sft", action="store_true", help="Train on role-tagged JSONL trajectories")
    p.add_argument("--lengths", type=int, nargs="+")
    p.add_argument("--retrieval-4k-32k", action="store_true", default=argparse.SUPPRESS,
                   help="Fit direct passkey recall before extending beyond 32K")
    p.add_argument("--steps-per-stage", type=int, nargs="+", required=True)
    p.add_argument("--require-4k-gate", type=float, default=.80,
                   help="Required exact recall on the committed 4K source before 32K+ extension")
    p.add_argument("--4k-gate-report", dest="gate_report", type=Path,
                   help="Defaults to recall_gate_4k.json inside the committed source checkpoint")
    p.add_argument("--sequence-parallel", action=argparse.BooleanOptionalAction, default=True,
                   help="Use the entire torchrun world for one Ulysses sequence group")
    p.set_defaults(seq_len=None, lr=5e-6)
    args = p.parse_args(argv)
    if args.steps is not None or args.tokens is not None or args.seq_len is not None:
        p.error("Use --steps-per-stage and --lengths for the curriculum")
    if not args.data or args.hf_data or args.teacher_fp8:
        p.error("The student-only curriculum requires --data with a local corpus")
    if args.sft and args.data.suffix == ".bin":
        p.error("SFT requires JSONL messages with assistant answers")
    recall_focus = getattr(args, "retrieval_4k_32k", False)
    if recall_focus and args.sft:
        p.error("--retrieval-4k-32k cannot be combined with --sft")
    allowed = RECALL_CONTEXTS if recall_focus else SFT_CONTEXTS if args.sft else CONTEXTS
    if args.lengths and not set(args.lengths).issubset(allowed):
        p.error(f"Choose context lengths from {allowed}")
    args.plan = schedule(args.lengths or allowed, args.steps_per_stage)
    args.steps = sum(count for _, count in args.plan)
    args.seq_len = args.plan[0][0]
    validate_stage(args)
    if max(length for length, _ in args.plan) >= 32768:
        try:
            check_source_gate(args)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            p.error(f"Cannot launch 32K+ until the 4K retrieval gate passes: {exc}")

    def loss_factory(student, teacher, tok, device):
        def loss(batch):
            ids, labels = (x.to(device) for x in batch)
            return context_loss(student, ids, labels, sequence_parallel=args.sequence_parallel,
                                chunk=args.logit_chunk)
        return loss

    train(args, "long-sft" if args.sft else "extension", partial(curriculum, args), loss_factory,
          student_factory=partial(make_student, args), length_for_step=partial(length_at, args.plan))


if __name__ == "__main__":
    main()
