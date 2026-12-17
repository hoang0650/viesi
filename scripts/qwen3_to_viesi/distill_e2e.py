"""Stage 2: strict model-only DCP transfer, then full Qwen3 KL + next-token CE."""
from __future__ import annotations

import argparse
from functools import partial
import itertools
import json
import math
from pathlib import Path
import re

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict

from viesi import ViesiModel, ensure_long_horizon_ssm_heads_
from scripts.llama3_to_viesi.common import read_config
from scripts.llama3_to_viesi.data import packed_batches
from scripts.llama3_to_viesi.distill import (
    add_common_args, distillation_loss, load_teacher, shard_student, train,
)
from scripts.llama3_to_viesi.training_checkpoint import OPTIONS, _metadata
from .distill_qwen3 import validate_checkpoint
from .needle_data import mix_needles
from .sanity_eval_viesi import resolve_checkpoint
from .transplant_qwen3 import TEACHER

REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def resolve_source(path, expected_step=None):
    directory, step = resolve_checkpoint(Path(path))
    if not (directory / ".metadata").is_file():
        raise FileNotFoundError(f"Missing DCP metadata in {directory}")
    if step is None:
        match = re.fullmatch(r"step_(\d+)", directory.name)
        step = int(match[1]) if match else None
    if expected_step is not None and step != expected_step:
        raise ValueError(f"Expected DCP step {expected_step}, got {step}")
    return directory


def transfer_weights(student, source):
    """DCP reads each rank's destination shards, ignoring stage-1 optimizer state."""
    weights = get_model_state_dict(student, options=OPTIONS)
    meta, names = _metadata(source, weights, None)
    for key, tensor in weights.items():
        spec = meta.state_dict_metadata[names[key]]
        if spec.size != tensor.shape or spec.properties.dtype != tensor.dtype:
            raise ValueError(f"Source shape or dtype mismatch for {key}")
    dcp.load({"model": weights}, checkpoint_id=source,
             planner=dcp.DefaultLoadPlanner(allow_partial_load=False))
    set_model_state_dict(student, weights, options=OPTIONS)


def retrieval_options(args):
    # --checkpoint can be the original transplant. Preserve the actual DCP's
    # content heads when continuing into the extension/SFT curriculum.
    root = args.dcp.parent
    source = read_config(root if (root / "viesi_config.json").is_file() else args.checkpoint)
    return {name: getattr(args, name, getattr(source, name))
            for name in ("global_retrieval_heads", "global_retrieval_scale")}


def make_student(args, mesh, device):
    # Materialize after sharding. In particular, no rank places all 8B FP32
    # parameters and moments on a single accelerator to bootstrap a stage.
    with torch.device("meta"):
        core = ViesiModel(read_config(args.checkpoint))
    rope = {name: getattr(args, name) for name in (
        "global_rope_theta", "yarn_factor", "yarn_beta_fast", "yarn_beta_slow"
    ) if getattr(args, name) is not None}
    core.configure_long_context(long_context_rope=getattr(args, "long_context_rope", True),
                                global_kv_dtype="native", **rope, **retrieval_options(args))
    # DCP tensor names and shapes cannot detect a different window, rotary
    # convention, normalization epsilon or choice of global attention layers.
    if args.resume and read_config(args.output) != core.config:
        raise ValueError("Cannot resume with a different model config from the saved stage")
    if args.sequence_parallel:
        from .sequence_parallel import enable_sequence_parallel
        enable_sequence_parallel(core)
    student = shard_student(core, mesh, checkpoint_layers=not args.no_activation_checkpointing,
                            mixed_precision=device.type == "cuda", cpu_offload=args.cpu_offload)
    student.to_empty(device="cpu" if args.cpu_offload else device)
    if not args.resume:
        transfer_weights(student, args.dcp)
        if args.slow_head_fraction:
            ensure_long_horizon_ssm_heads_(core, fraction=args.slow_head_fraction)
    if args.compile_student:
        # Module.compile preserves state names and FSDP hooks across DCP saves.
        for layer in core.layers:
            layer["hybrid"].compile(dynamic=False)
            layer["mod_moe"].compile(dynamic=False)
    return student


def micro_batches(pairs, size):
    """Consume only complete microbatches. The training loop checks every rank."""
    pairs = iter(pairs)
    while len(batch := list(itertools.islice(pairs, size))) == size:
        cols = tuple(zip(*batch, strict=True))
        if len(cols) not in (2, 3, 4):
            raise ValueError("Expected IDs and labels, optional weights and source pairs")
        tensors = tuple(torch.tensor(col, dtype=torch.float32 if i == 2 else torch.long)
                        for i, col in enumerate(cols[:3]))
        if len(cols) == 4:
            # A plain-document rank still participates with one ignored row.
            width = max(1, max(map(len, cols[3])))
            alignment = torch.full((size, width, 2), -1, dtype=torch.long)
            for b, row in enumerate(cols[3]):
                for j, (dst, src) in enumerate(row):
                    if (not 0 <= src < dst < len(cols[0][b]) or cols[1][b][src] != -100
                            or cols[1][b][dst] != cols[0][b][src]):
                        raise ValueError("Invalid causal retrieval pair")
                    alignment[b, j, 0], alignment[b, j, 1] = dst, src
            tensors = (*tensors, alignment)
        yield tensors


def e2e_loss(student, teacher, ids, labels, *, alpha, temperature, chunk, token_weights=None,
             retrieval=None, retrieval_weight=0.):
    """Use alpha for KL. The older shared loss takes the CE coefficient."""
    if not 0 <= alpha <= 1 or not 1 <= temperature <= 2:
        raise ValueError("Expected alpha in [0,1] and temperature in [1,2]")
    return distillation_loss(student, teacher, ids, labels, "end2end", alpha=1 - alpha,
                             temperature=temperature, scale_kl=False, chunk=chunk,
                             retrieval=retrieval, retrieval_weight=retrieval_weight,
                             token_weights=token_weights, sparse=token_weights is not None)


def loss_factory(args, student, teacher, tok, device):
    from transformers import AutoTokenizer
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher, revision=args.teacher_revision,
                                                 trust_remote_code=False)
    # Keep the vocabulary guard even for CE-only runs that skip teacher weights.
    if (tok.get_vocab() != teacher_tok.get_vocab()
            or (args.alpha and student.core.config.vocab_size != teacher.config.vocab_size)):
        raise ValueError("Teacher/student token mappings and LM head sizes must agree")

    def loss(item):
        ids, labels, weights, *pairs = (x.to(device) for x in item)
        return e2e_loss(student, teacher, ids, labels, alpha=args.alpha,
                        retrieval=pairs[0] if pairs else None,
                        retrieval_weight=getattr(args, "retrieval_weight", 0.),
                        temperature=args.temperature, chunk=args.logit_chunk, token_weights=weights)
    return loss


def e2e_optimizer_groups(student, lr):
    """Give only MLA projections the 3x schedule, not their norms or biases."""
    attention = {i for i, layer in enumerate(student.core.layers) if layer["hybrid"].use_attention}
    keys = ("mla_retrieval", "backbone", "zero_decay")
    grouped = {k: [] for k in keys}
    for name, param in student.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        no_decay = (leaf in {"A_log", "dt_bias", "D"} or "norm" in name.lower()
                    or "embedding" in name.lower() or "embed_tokens" in name
                    or leaf.endswith("bias") or param.ndim < 2)
        projection = re.search(r"(?:^|\.)layers\.(\d+)\.hybrid\.core\."
                               r"(q_kv|k_up|v_up|o_proj|kv_down|q_proj|k_proj|v_proj)\.", name)
        group = ("zero_decay" if no_decay else "mla_retrieval"
                 if projection and int(projection[1]) in attention else "backbone")
        grouped[group].append(param)
    if any(not grouped[k] for k in keys):
        raise ValueError("Stage 2 requires MLA, backbone and zero-decay trainables")
    return [{"name": k, "params": grouped[k], "lr_scale": 3. if k == "mla_retrieval" else 1.,
             "lr": (3. if k == "mla_retrieval" else 1.) * lr,
             "weight_decay": 0. if k == "zero_decay" else .01} for k in keys]


def probe_4k(student, tok, device, rank, step, checkpoint):
    from .recall_probe import run_probe, write_gate_evidence

    @torch.no_grad()
    def generate(ids):
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        output, cache = [], None
        # Identical forward count even if one rank hits EOS; no divergent FSDP collectives.
        for _ in range(12):
            result = student(tokens, probe=True, probe_cache=cache)
            tokens, cache = result.logits[:, -1].argmax(-1, keepdim=True), result.cache
            output.append(int(tokens[0, 0].item()))
        return output

    def emit(line):
        row = json.loads(line)
        print(json.dumps({"step": step, **row}, ensure_ascii=True), flush=True)

    was_training = student.training
    try:
        student.eval()
        report = run_probe(tok, generate, emit=emit if rank == 0 else None)
    finally:
        student.train(was_training)
    error = [None]
    if rank == 0:
        try:
            if student.core.config.long_context_rope:
                # Qualitative logs are still useful; scaled runs cannot certify
                # the unscaled 4K gate.
                return_report = checkpoint / "recall_probe_scaled_4k.json"
                from .sanity_eval_viesi import write_report
                write_report(return_report, report)
            else:
                write_gate_evidence(report, checkpoint, checkpoint / "recall_gate_4k.json")
        except (OSError, ValueError) as exc:
            error[0] = str(exc)
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise ValueError(f"Could not record step {step} retrieval evidence: {error[0]}")


def stage_parser(description):
    p = argparse.ArgumentParser(description=description)
    add_common_args(p)
    p.add_argument("--dcp", type=Path, required=True,
                   help="Source DCP step directory or training root with resume.json")
    p.add_argument("--teacher-revision", default=REVISION)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--compile-student", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--export-final", action="store_false", dest="checkpoint_only",
                   help="Also gather a BF16 native inference export on rank 0 CPU")
    p.add_argument("--global-rope-theta", type=float)
    p.add_argument("--yarn-factor", type=float)
    p.add_argument("--yarn-beta-fast", type=float)
    p.add_argument("--yarn-beta-slow", type=float)
    p.set_defaults(teacher=TEACHER, checkpoint_only=True, slow_head_fraction=0.,
                   sequence_parallel=False, lr=1e-5)
    return p


def validate_stage(args, expected_step=None):
    if args.micro_batch_size < 1 or args.grad_accum < 1 or args.logit_chunk < 1:
        raise ValueError("Microbatch, accumulation and tile sizes must be positive")
    if not args.data and not args.hf_data:
        raise ValueError("Provide a dataset")
    validate_checkpoint(args)
    # Pin the resolved directory in the resume signature, even when a newer
    # checkpoint appears later under the same training root.
    args.dcp = resolve_source(args.dcp, expected_step)


def main(argv=None):
    p = stage_parser(__doc__)
    p.add_argument("--alpha", type=float, default=.5, help="Teacher KL coefficient")
    p.add_argument("--temperature", type=float, default=1.5)
    p.add_argument("--slow-head-fraction", type=float, default=0.)
    p.add_argument("--needle-loss-weight", type=float, default=8.)
    # Suppressed defaults preserve the exact signature of earlier DCP runs.
    p.add_argument("--global-retrieval-heads", type=int, default=argparse.SUPPRESS,
                   help="Leading content-only heads in each Global MLA layer")
    p.add_argument("--global-retrieval-scale", type=float, default=argparse.SUPPRESS,
                   help="Positive query gain for content heads")
    p.add_argument("--retrieval-weight", type=float, default=argparse.SUPPRESS,
                   help="Weight on causal source-position CE for synthetic answers")
    p.add_argument("--varied-passkeys", action="store_true", default=argparse.SUPPRESS,
                   help="Vary passkey wording and supervise only the answer and EOS")
    p.add_argument("--paired-passkeys", action="store_true", default=argparse.SUPPRESS,
                   help="Use two of five passkey slots per 20 examples for a shared two-record "
                        "context with different queries and answer-only labels")
    p.add_argument("--long-context-rope", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--probe-every", type=int, default=100)
    p.add_argument("--expected-source-step", type=int, help="Optional source checkpoint pin")
    p.add_argument("--compile-teacher", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(seq_len=4096, stage="end2end", lr=2e-5, warmup=50)
    args = p.parse_args(argv)
    if args.steps is None and args.tokens is None:
        args.steps = 500
    if args.seq_len != 4096:
        p.error("Needle-focused Stage 2 requires --seq-len 4096")
    if not 0 <= args.alpha <= 1 or not 1 <= args.temperature <= 2 or not 0 <= args.slow_head_fraction <= 1:
        p.error("Invalid alpha, temperature or slow head fraction")
    if (not math.isfinite(args.needle_loss_weight) or args.needle_loss_weight < 1
            or not math.isfinite(args.lr) or args.lr <= 0 or args.warmup < 0 or args.probe_every < 0):
        p.error("Invalid needle weight, learning rate, warmup or probe cadence")
    weight = getattr(args, "retrieval_weight", 0.)
    if not math.isfinite(weight) or weight < 0:
        p.error("--retrieval-weight must be finite and nonnegative")
    validate_stage(args, expected_step=args.expected_source_step)
    if weight and not retrieval_options(args)["global_retrieval_heads"]:
        p.error("--retrieval-weight requires --global-retrieval-heads")

    def stream(tok, rank, world):
        pairs = packed_batches(args, tok, rank, world)
        weighted = mix_needles(tok, pairs, rank=rank, world=world, seed=args.seed,
                               needle_loss_weight=args.needle_loss_weight, align=weight > 0,
                               varied_passkeys=getattr(args, "varied_passkeys", False),
                               paired_passkeys=getattr(args, "paired_passkeys", False))
        return micro_batches(weighted, args.micro_batch_size)

    train(args, args.stage, stream, partial(loss_factory, args),
          teacher_factory=partial(load_teacher, args) if args.alpha else None,
          student_factory=partial(make_student, args),
          optimizer_groups_factory=e2e_optimizer_groups,
          step_probe=probe_4k if args.probe_every else None)


if __name__ == "__main__":
    main()
