"""Launch via torchrun. Only the student participates in FSDP."""
import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import config_dict, layer_map, load_core, save_core, copy_provenance
from .data import packed_batches
from .training_checkpoint import load_training, save_training, export_model


def freeze_for(core, stage):
    for name, p in core.named_parameters():
        if stage == "layerwise":
            train = ".hybrid.core." in name and "norm" not in name
        elif stage == "recovery1":
            train = name.startswith(("token_embedding.", "lm_head."))
        else:
            train = True
        p.requires_grad_(train)


def optimizer_groups(model, decay=.1):
    groups = {decay: [], 0.0: []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        no_decay = (leaf in {"A_log", "dt_bias", "D"} or "norm" in name.lower()
                    or "embedding" in name.lower() or leaf.endswith("bias") or p.ndim < 2)
        groups[0.0 if no_decay else decay].append(p)
    return [{"params": params, "weight_decay": wd} for wd, params in groups.items() if params]


class LoRALinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Linear(base.in_features, rank, bias=False, dtype=base.weight.dtype, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, dtype=base.weight.dtype, device=base.weight.device)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


def add_mlp_lora(core, rank):
    for layer in core.layers:
        dense = layer["mod_moe"].dense
        for name in ("w1", "w2", "w3"):
            setattr(dense, name, LoRALinear(getattr(dense, name), rank))


class StageModel(nn.Module):
    def __init__(self, core, checkpoint_layers=True):
        super().__init__()
        self.core = core
        self.checkpoint_layers = checkpoint_layers

    def forward(self, ids, refs=None, probe_layer=None, *, probe=False, probe_cache=None,
                retrieval=None):
        if retrieval is not None and (probe or refs is not None or not self.core.config.global_retrieval_heads):
            raise ValueError("Source alignment requires E2E training with Global MLA retrieval heads")
        if probe:
            # Keep the root FSDP forward and child FSDP hooks active for cached inference.
            return (self.core.prefill(ids, num_logits_to_keep=1) if probe_cache is None
                    else self.core.decode_one_token(ids, probe_cache))
        h = self.core.token_embedding(ids)
        aux = None
        match = h.new_zeros((), dtype=torch.float32)
        for i, layer in enumerate(self.core.layers):
            supervise = retrieval is not None and i in self.core.config.global_mla_indices

            def block(x, layer=layer, supervise=supervise):
                if supervise:
                    x, alignment = layer["hybrid"](x, retrieval=retrieval)
                    return layer["mod_moe"](x).hidden_states, alignment
                return layer["mod_moe"](layer["hybrid"](x)).hidden_states
            if self.checkpoint_layers and torch.is_grad_enabled():
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
            if supervise:
                h, alignment = h
                match = match + alignment / len(self.core.config.global_mla_indices)
            if refs is not None:
                match = match + F.mse_loss(h.float(), refs[i].float())
            if i == probe_layer:
                aux = h
        return self.core.final_norm(h), match, aux

    def logits(self, h):
        return self.core._readout(h)


def teacher_body(model, ids, need_layers):
    captured, handles = [], []
    def hook(_mod, _inp, value):
        captured.append((value[0] if isinstance(value, tuple) else value).detach())
    if need_layers:
        handles = [layer.register_forward_hook(hook) for layer in model.model.layers]
    try:
        with torch.no_grad():
            final = model.model(input_ids=ids, use_cache=False).last_hidden_state.detach()
    finally:
        for handle in handles:
            handle.remove()
    return final, captured


class DistillationHead(nn.Linear):
    """Keep all tiled recomputations inside one FSDP head forward."""

    @classmethod
    def from_linear(cls, base):
        head = cls(base.in_features, base.out_features, bias=base.bias is not None, device="meta")
        head.weight = base.weight
        if base.bias is not None:
            head.bias = base.bias
        return head

    def forward(self, hidden, targets=None, **kwargs):
        def lm(x):
            return F.linear(x, self.weight, self.bias)
        if targets is None:
            return lm(hidden)
        return _tiled_loss(lm, hidden, targets, **kwargs)


def logit_loss(student, hidden, targets, **kwargs):
    if isinstance(student.core.lm_head, DistillationHead):
        return student.core.lm_head(hidden, targets, **kwargs)
    return _tiled_loss(student.logits, hidden, targets, **kwargs)


def _tiled_loss(readout, hidden, targets, *, teacher=None, teacher_hidden=None,
               alpha=.5, temperature=2., vocab=None, chunk=64, sparse=False, stride=1,
               aligned=False, scale_kl=True, token_weights=None):
    """Keep at most one tile of logits live, even when ranks have unequal work."""
    # A label and its weight describe the token to PREDICT, not the input.
    if token_weights is not None and token_weights.shape != targets.shape:
        raise ValueError("Token weights must match unshifted labels")
    if not aligned:
        hidden, targets = hidden[:, :-1], targets[:, 1:]
        if teacher_hidden is not None:
            teacher_hidden = teacher_hidden[:, :-1]
        if token_weights is not None:
            token_weights = token_weights[:, 1:]
    if not sparse and stride > 1:
        hidden, targets = hidden[:, ::stride], targets[:, ::stride]
        if teacher_hidden is not None:
            teacher_hidden = teacher_hidden[:, ::stride]
        if token_weights is not None:
            token_weights = token_weights[:, ::stride]
    valid = targets.ne(-100)
    weights = valid.float()
    world = 1
    if token_weights is not None:
        weights = torch.where(valid, token_weights.float(), weights)
        # Normalize each example before averaging across the data ranks.
        # Otherwise a concurrent plain 4K document can drown a small needle span.
        per_row = weights.sum(-1, keepdim=True)
        weights = weights / per_row.clamp_min(1)
        denominator = per_row.gt(0).float().sum()
        if dist.is_initialized():
            dist.all_reduce(denominator)
            world = dist.get_world_size()
    else:
        denominator = weights.sum()
    if sparse:
        # Boolean indexing repeats nonzero (and a device sync) for every tensor.
        indices = valid.nonzero(as_tuple=True)
        hidden, targets = hidden[indices].unsqueeze(0), targets[indices].unsqueeze(0)
        weights = weights[indices].unsqueeze(0)
        if teacher_hidden is not None:
            teacher_hidden = teacher_hidden[indices].unsqueeze(0)

    def tile(sh, y, th, w):
        scores = readout(sh)[..., :vocab].float()
        if th is None or alpha:
            per_token_ce = F.cross_entropy(scores.flatten(0, 1), y.flatten(),
                                           ignore_index=-100, reduction="none")
            ce = (per_token_ce * w.flatten()).sum()
            if th is None or alpha == 1:
                return ce
        with torch.no_grad():
            t = F.softmax(teacher.lm_head(th)[..., :vocab].float() / temperature, dim=-1)
        kld = F.kl_div(F.log_softmax(scores / temperature, dim=-1), t, reduction="none")
        factor = (1 - alpha) * (temperature**2 if scale_kl else 1.)
        kl = factor * (kld.sum(-1) * w).sum()
        return alpha * ce + kl if alpha else kl

    total = hidden.new_zeros((), dtype=torch.float32)
    # The FSDP-wrapped DistillationHead is called once per rank. Its internal
    # F.linear tiles have no collectives, so a sparse rank need not pad to a
    # peer's dense tile count. Still involve the head on an entirely empty rank.
    count = max(1, math.ceil(hidden.shape[1] / chunk))
    for i in range(0, count * chunk, chunk):
        h = hidden[:, i:i + chunk]
        labels = targets[:, i:i + chunk]
        tile_weights = weights[:, i:i + chunk]
        teacher_tile = None if teacher_hidden is None else teacher_hidden[:, i:i + chunk]
        if h.shape[1] == 0:
            # Keep head collectives and a differentiable zero on empty ranks.
            h = hidden.sum(dim=1, keepdim=True) * 0
            labels = targets.new_full(h.shape[:2], -100)
            tile_weights = weights.new_zeros(h.shape[:2])
            if teacher_tile is not None:
                teacher_tile = teacher_hidden.new_zeros((*h.shape[:2], teacher_hidden.shape[-1]))
        # A single query/answer span already fits the tile memory budget.
        if count == 1:
            total = tile(h, labels, teacher_tile, tile_weights)
        else:
            total = total + checkpoint(tile, h, labels, teacher_tile, tile_weights, use_reentrant=False)
    return world * total / denominator.clamp_min(1)


def distillation_loss(student, teacher, ids, labels, stage, *, retrieval=None,
                      retrieval_weight=0., **kwargs):
    if retrieval is None and retrieval_weight:
        raise ValueError("Retrieval alignment has no source labels")
    if retrieval is not None:
        if stage != "end2end" or not math.isfinite(retrieval_weight) or retrieval_weight <= 0:
            raise ValueError("Retrieval alignment requires positive weight and E2E training")
    # Finish the frozen teacher first, before retaining student activations.
    selected = None
    if stage != "end2end" or kwargs.get("alpha") != 1:
        compiled = getattr(teacher, "_viesi_compiled_body", None)
        last, refs = (compiled(ids) if compiled is not None
                      else teacher_body(teacher, ids, stage == "layerwise"))
        if stage == "layerwise":
            selected = [refs[i] for i in layer_map(len(refs), len(student.core.layers))]
        else:
            kwargs.update(teacher=teacher, teacher_hidden=last)
    if retrieval is not None:
        # FSDP averages gradients. Count aligned tokens once per microbatch,
        # outside activation checkpointing, including ranks with plain text only.
        count = retrieval[..., 1].ge(0).sum()
        world = 1
        if dist.is_initialized():
            dist.all_reduce(count)
            world = dist.get_world_size()
        hidden, match, _ = student(ids, retrieval=retrieval)
        return (logit_loss(student, hidden, labels, **kwargs)
                + match * (world * retrieval_weight) / count.clamp_min(1))
    hidden, match, _ = student(ids, selected)
    if stage == "layerwise":
        return match
    return logit_loss(student, hidden, labels, **kwargs)


def compile_teacher_body(teacher, need_layers, **options):
    """Compile the frozen body, leaving the separately tiled LM head untouched."""
    body = teacher.model
    pre_norm = []

    def capture(_module, inputs):
        pre_norm.append(inputs[0].detach())

    # HF hidden_states excludes the final block's pre-norm output.
    if need_layers:
        body.norm.register_forward_pre_hook(capture)

    @torch.no_grad()
    def forward(ids):
        pre_norm.clear()
        out = body(input_ids=ids, use_cache=False, output_hidden_states=need_layers)
        layers = (*out.hidden_states[1:-1], pre_norm[0]) if need_layers else ()
        pre_norm.clear()
        return out.last_hidden_state.detach(), layers

    return torch.compile(forward, dynamic=False, **options)


def step_lr(step, steps, warmup, lr):
    frac = max(0, step - warmup) / max(1, steps - warmup)
    return lr * (step / max(1, warmup) if step <= warmup
                 else .5 * (1 + math.cos(math.pi * frac)))


def shard_student(core, mesh, *, checkpoint_layers, mixed_precision=True, cpu_offload=False):
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    if (core.config.spectral_loss or core.config.spectral_rope or core.config.complex_ssm
            or getattr(core.config.recurrent_depth, "enable_contraction_exit", False)
            or getattr(core.config.recurrent_depth, "enable_fixed_depth", False)):
        raise ValueError("Spectral trials require the native unsharded training loop")

    opts = {"mesh": mesh, "reshard_after_forward": True}
    if mixed_precision:
        opts["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    if cpu_offload:
        opts["offload_policy"] = CPUOffloadPolicy()
    for layer in core.layers:
        fully_shard(layer["hybrid"], **opts)
        fully_shard(layer["mod_moe"], **opts)
    fully_shard(core.token_embedding, **opts)
    fully_shard(core.final_norm, **opts)
    if core.lm_head is None:
        raise ValueError("This distributed recipe requires untied embeddings")
    core.lm_head = DistillationHead.from_linear(core.lm_head)
    fully_shard(core.lm_head, **opts)
    return fully_shard(StageModel(core, checkpoint_layers), **opts)


def add_common_args(p):
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--hf-data")
    p.add_argument("--data-revision")
    p.add_argument("--data-config")
    p.add_argument("--data-split", default="train")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--steps", type=int)
    p.add_argument("--tokens", type=int)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--sync-every-microstep", action="store_true",
                   help="Reduce-scatter each microstep to avoid storing full accumulated gradients")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--checkpoint-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, help="Pause at this step, without changing the LR horizon")
    p.add_argument("--checkpoint-only", action="store_true", help="Skip final inference export")
    p.add_argument("--cpu-offload", action="store_true")
    p.add_argument("--teacher-fp8", action="store_true")
    p.add_argument("--no-activation-checkpointing", action="store_true")
    p.add_argument("--logit-chunk", type=int, default=64)
    p.add_argument("--peak-tflops-per-gpu", type=float)
    p.add_argument("--wandb-project")
    p.add_argument("--seed", type=int, default=42)


def setup():
    if not torch.cuda.is_available() or "RANK" not in os.environ:
        raise RuntimeError("Use Linux CUDA and torchrun, even for one GPU")
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    return rank, world, torch.device("cuda", local)


def train(args, stage, stream_factory, loss_factory, *, teacher_factory=None, lora_rank=0,
          student_factory=None, length_for_step=None, optimizer_groups_factory=None,
          step_probe=None):
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoTokenizer

    rank, world, device = setup()
    try:
        if args.seq_len < 2 or args.grad_accum < 1 or args.logit_chunk < 1:
            raise ValueError("Invalid sequence length, accumulation, or logits tile")
        samples = getattr(args, "micro_batch_size", 1) * args.grad_accum
        if not getattr(args, "sequence_parallel", False):
            samples *= world
        tokens_step = samples * args.seq_len
        if length_for_step and args.tokens is not None:
            raise ValueError("Use a step budget for variable context lengths")
        if (args.steps is None) == (args.tokens is None):
            raise ValueError("Pass exactly one of --steps or --tokens")
        steps = args.steps if args.steps is not None else math.ceil(args.tokens / tokens_step)
        if steps < 1:
            raise ValueError("Invalid training budget")
        if not args.resume and args.output.exists():
            raise FileExistsError(args.output)
        torch.manual_seed(args.seed)
        tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        mesh = init_device_mesh(device.type, (world,))
        gpu = device.type == "cuda"
        if student_factory is None:
            core = load_core(args.checkpoint)
            freeze_for(core, stage)
            if lora_rank:
                add_mlp_lora(core, lora_rank)
            student = shard_student(core.float(), mesh, checkpoint_layers=not args.no_activation_checkpointing,
                                    mixed_precision=gpu, cpu_offload=args.cpu_offload)
        else:
            student = student_factory(mesh, device)
            core = student.core
        param_groups = (optimizer_groups(student) if optimizer_groups_factory is None
                        else optimizer_groups_factory(student, args.lr))
        group_specs = [(g.get("lr_scale", 1.), g["weight_decay"], g.get("name")) for g in param_groups]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr,
                                      betas=(.9, .95), fused=gpu and not args.cpu_offload, foreach=False)
        teacher = teacher_factory(device) if teacher_factory else None
        loss_fn = loss_factory(student, teacher, tok, device)
        stream = stream_factory(tok, rank, world)
        data_identity = None
        if args.data is not None:
            stat = args.data.stat()
            data_identity = [stat.st_size, stat.st_mtime_ns]
        signature = json.dumps({k: str(v) for k, v in vars(args).items()
                                if k not in ("resume", "wandb_project", "checkpoint_every",
                                             "stop_after", "checkpoint_only")} |
                               {"world": world, "stage": stage, "lora": lora_rank, "data_identity": data_identity}, sort_keys=True)
        start = 0
        stop = steps if args.stop_after is None else args.stop_after
        if not 1 <= stop <= steps:
            raise ValueError("--stop-after must be within the scheduled training budget")
        if args.resume:
            progress = load_training(student, optimizer, args.output, signature)
            start = progress["step"]
            if not 1 <= start <= stop:
                raise ValueError("Resume step exceeds requested stop step")
            if (progress["batches_consumed"] != start * args.grad_accum
                    or progress["scheduler"] != {"step": start, "horizon": steps,
                                                  "lr": step_lr(start, steps, args.warmup, args.lr)}
                    or len(optimizer.param_groups) != len(group_specs)
                    or any(g["lr"] != progress["scheduler"]["lr"] * scale
                           or g.get("lr_scale", 1.) != scale or g["weight_decay"] != decay
                           or g.get("name") != name
                           for g, (scale, decay, name) in zip(optimizer.param_groups, group_specs))):
                raise ValueError("Invalid saved cursor or scheduler state")
            stream = itertools.islice(stream, progress["batches_consumed"], None)
        elif rank == 0:
            args.output.mkdir(parents=True)
            if student_factory is not None:
                # DCP stores tensors, not rotary configuration or tokenizer.
                (args.output / "viesi_config.json").write_text(
                    json.dumps(config_dict(core.config), indent=2), encoding="utf-8")
                tok.save_pretrained(args.output)
                copy_provenance(args.checkpoint, args.output)
        dist.barrier()

        wandb = None
        if rank == 0 and args.wandb_project:
            import wandb
            wandb.init(project=args.wandb_project, config=json.loads(signature))
        seen = (samples * sum(length_for_step(i) for i in range(1, start + 1))
                if length_for_step else start * tokens_step)
        for step in range(start + 1, stop + 1):
            length = length_for_step(step) if length_for_step else args.seq_len
            tokens_step = samples * length
            seen += tokens_step
            torch.manual_seed(args.seed + step)
            lr = step_lr(step, steps, args.warmup, args.lr)
            for g in optimizer.param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.)
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
            ts = time.perf_counter()
            accumulated = torch.zeros((), device=device)
            items = list(itertools.islice(stream, args.grad_accum))
            ready = torch.tensor(len(items) == args.grad_accum, dtype=torch.int32, device=device)
            dist.all_reduce(ready, op=dist.ReduceOp.MIN)
            if not ready.item():
                raise RuntimeError("Dataset exhausted on at least one rank; use a larger source")
            for micro, item in enumerate(items):
                last = micro == args.grad_accum - 1
                student.set_requires_gradient_sync(last or args.sync_every_microstep)
                student.set_is_last_backward(last)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                    loss = loss_fn(item)
                (loss / args.grad_accum).backward()
                accumulated += loss.detach() / args.grad_accum
            # Check loss and gradient finiteness collectively before AdamW.
            grad_norm = clip_sharded(student, device, loss=accumulated)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if gpu:
                torch.cuda.synchronize(device)
            elapsed = torch.tensor(time.perf_counter() - ts, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            memory = torch.tensor(torch.cuda.max_memory_allocated(device) if gpu else 0,
                                  dtype=torch.int64, device=device)
            dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            if rank == 0:
                speed = tokens_step / elapsed.item()
                log = {"step": step, "loss": accumulated.item() / world,
                       "tokens": seen, "seq_len": length, "tok_per_s": speed,
                       "peak_allocated_gib": memory.item() / 2**30, "lr": lr}
                if optimizer_groups_factory is not None:
                    log["grad_norm_before_clip"] = grad_norm.item()
                    log["group_lr"] = {g["name"]: g["lr"] for g in optimizer.param_groups}
                if args.peak_tflops_per_gpu and stage == "end2end" and not lora_rank:
                    log["student_mfu_proxy_6N"] = 6 * sum(p.numel() for p in core.parameters()) * speed / (
                        world * args.peak_tflops_per_gpu * 1e12)
                print(json.dumps(log), flush=True)
                if wandb:
                    wandb.log(log, step=step)
            deadline = int(os.getenv("VIESI_STOP_TRAIN_AT_UNIX", "0"))
            time_up = False
            if deadline:
                flag = torch.tensor(rank == 0 and time.time() >= deadline, dtype=torch.int32, device=device)
                dist.broadcast(flag, src=0)
                time_up = bool(flag.item())
            boundary = length_for_step and step < steps and length_for_step(step + 1) != length
            probe_due = step_probe is not None and not time_up and step % args.probe_every == 0
            if (time_up or step == stop or boundary or probe_due
                    or (args.checkpoint_every and step % args.checkpoint_every == 0)):
                progress = {"step": step, "batches_consumed": step * args.grad_accum,
                            "scheduler": {"step": step, "horizon": steps, "lr": lr}}
                peak_delta = save_training(student, optimizer, args.output, signature, progress, device)
                if rank == 0:
                    print(json.dumps({"checkpoint_step": step,
                                      "checkpoint_extra_allocated_gib": peak_delta[0],
                                      "checkpoint_extra_reserved_gib": peak_delta[1]}), flush=True)
            if probe_due:
                step_probe(student, tok, device, rank, step, args.output / f"step_{step:08d}")
            if time_up:
                print(f"Graceful deadline reached at step {step}", flush=True)
                break
        if rank == 0:
            if stop == steps and not args.checkpoint_only and (start == steps or not time_up):
                raw = export_model(args.output / f"step_{steps:08d}")
                if lora_rank:
                    raw = merge_lora(raw)
                raw = {k: v.bfloat16() if v.is_floating_point() else v for k, v in raw.items()}
                save_core(core, args.output, state=raw)
                tok.save_pretrained(args.output)
                copy_provenance(args.checkpoint, args.output)
            if wandb:
                wandb.finish()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def clip_sharded(model, device, limit=1.0, loss=None):
    groups = {}
    for p in model.parameters():
        if p.grad is None:
            continue
        if not hasattr(p.grad, "to_local"):
            raise RuntimeError("Gradient must be sharded")
        g = p.grad.to_local()
        groups.setdefault((g.device, g.dtype), []).append(g)
    total = torch.zeros(2, device=device)
    for grads in groups.values():
        norms = torch._foreach_norm(grads, 2, dtype=torch.float32)
        total[0].add_(torch.stack(norms).square().sum().to(device))
    if loss is not None:
        total[1].copy_(loss)
    dist.all_reduce(total)
    if not total.isfinite().all().item():
        raise FloatingPointError("Non-finite loss or gradient; AdamW step not applied")
    factor = (limit / total[0].sqrt().clamp_min(1e-8)).clamp_max(1.0)
    for (grad_device, _), grads in groups.items():
        torch._foreach_mul_(grads, factor.to(grad_device))
    if loss is not None:
        loss.copy_(total[1])
    return total[0].sqrt()


def merge_lora(raw):
    result = {}
    for k, v in raw.items():
        if k.endswith(".base.weight"):
            pre = k.removesuffix(".base.weight")
            result[pre + ".weight"] = v.float() + raw[pre + ".b.weight"].float() @ raw[pre + ".a.weight"].float()
        elif not k.endswith((".a.weight", ".b.weight")):
            result[k] = v
    return result


def load_teacher(args, device):
    from transformers import AutoModelForCausalLM
    t = AutoModelForCausalLM.from_pretrained(
        args.teacher, revision=args.teacher_revision, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    ).eval().requires_grad_(False).to(device)
    if args.teacher_fp8:
        if torch.cuda.get_device_capability(device) < (9, 0):
            raise RuntimeError("FP8 teacher requires Hopper or newer")
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_
        # Preserve the BF16 teacher logit head for the tiled KL target.
        quantize_(t.model, Float8DynamicActivationFloat8WeightConfig())
    if args.compile_teacher:
        t._viesi_compiled_body = compile_teacher_body(t, args.stage == "layerwise")
    return t


def main(argv=None, *, validate_checkpoint=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--stage", choices=["layerwise", "end2end"], required=True)
    p.add_argument("--teacher", default="Qwen/Qwen3-8B")
    p.add_argument("--teacher-revision", required=True)
    p.add_argument("--compile-teacher", action=argparse.BooleanOptionalAction, default=True,
                   help="Compile the frozen teacher body; --no-compile-teacher selects eager")
    p.add_argument("--mlp-lora-rank", type=int, default=0)
    p.add_argument("--alpha", type=float, default=.5)
    p.add_argument("--temperature", type=float, default=2.)
    args = p.parse_args(argv)
    if validate_checkpoint is not None:
        validate_checkpoint(args)
    if args.stage == "layerwise" and args.mlp_lora_rank:
        p.error("LoRA only applies to end-to-end training")
    if not 0 <= args.alpha <= 1 or args.temperature <= 0:
        p.error("Invalid alpha or temperature")
    if args.seq_len > 8192:
        p.error("The distillation recipe uses <=8192 tokens; extend the student after swap")
    def teacher_factory(device):
        return load_teacher(args, device)
    def loss_factory(model, teacher, tokenizer, device):
        from transformers import AutoTokenizer
        teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher, revision=args.teacher_revision,
                                                         trust_remote_code=False)
        if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError("Distillation requires identical teacher/student vocabulary before swap")
        if model.core.config.vocab_size != teacher.config.vocab_size:
            raise ValueError("Student and teacher LM heads differ in size")
        def fn(item):
            ids, labels = (torch.tensor([x], dtype=torch.long, device=device) for x in item)
            return distillation_loss(model, teacher, ids, labels, args.stage,
                                     alpha=args.alpha, temperature=args.temperature, chunk=args.logit_chunk,
                                     vocab=len(tokenizer))
        return fn
    train(args, args.stage, lambda tok, rank, world: packed_batches(args, tok, rank, world),
          loss_factory, teacher_factory=teacher_factory, lora_rank=args.mlp_lora_rank)


if __name__ == "__main__":
    main()
