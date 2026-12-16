"""Versioned, shard-only training checkpoints. Inference export never gathers on GPU."""
import json
import os
import re
import shutil

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions, get_state_dict, set_state_dict,
)


OPTIONS = StateDictOptions(full_state_dict=False, strict=True)
ADAM_SLOTS = {"step", "exp_avg", "exp_avg_sq"}


def _trainable(model):
    return sorted(name for name, p in model.named_parameters() if p.requires_grad)


def _groups(optim):
    return [list(g["params"]) for g in optim["param_groups"]]


def _validate_names(expected, actual, what):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f"{what}: missing={missing}, unexpected={extra}")


def _metadata(path, names, active):
    """DCP's strict planner catches missing keys, but ignores unexpected keys."""
    meta = dcp.FileSystemReader(path).read_metadata()
    paths = meta.planner_data
    model_paths = {parts[1]: key for key, parts in paths.items()
                   if len(parts) == 2 and parts[0] == "model"}
    _validate_names(names, model_paths, "Model state keys")
    if active is not None:
        expected = {(name, slot) for name in active for slot in ADAM_SLOTS}
        actual = {(parts[2], parts[3]) for parts in paths.values()
                  if len(parts) == 4 and tuple(parts[:2]) == ("optim", "state")}
        _validate_names(expected, actual, "AdamW moments")
    return meta, model_paths


def save_training(model, optimizer, root, signature, progress, device):
    """Save local FSDP shards, then atomically publish the committed step."""
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        before = (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
    weights, optim = get_state_dict(model, optimizer, options=OPTIONS)
    trainable = _trainable(model)
    groups = _groups(optim)
    _validate_names(trainable, [n for g in groups for n in g], "AdamW trainable keys")
    active = sorted(optim["state"])
    if not active or set(active) - set(trainable):
        raise ValueError("Missing or unexpected active AdamW state")
    for name in active:
        _validate_names(ADAM_SLOTS, optim["state"][name], f"AdamW slots for {name}")
    path = root / f"step_{progress['step']:08d}"
    # Keep DTensors sharded. DCP copies local chunks to CPU for serialization.
    dcp.save({"model": weights, "optim": optim}, checkpoint_id=path)
    extra = (0, 0)
    if cuda:
        torch.cuda.synchronize(device)
        extra = (torch.cuda.max_memory_allocated(device) - before[0],
                 torch.cuda.max_memory_reserved(device) - before[1])
    if dist.is_initialized():
        peaks = torch.tensor(extra, dtype=torch.int64, device=device)
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        extra = peaks.tolist()
    if not dist.is_initialized() or dist.get_rank() == 0:
        marker = root / "resume.json"
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 2, "signature": signature, "progress": progress,
                                   "trainable": trainable, "param_groups": groups,
                                   "active_optimizer": active}), encoding="utf-8")
        tmp.replace(marker)
        keep = int(os.getenv("VIESI_KEEP_TRAIN_CHECKPOINTS", "0"))
        if keep >= 2:
            committed = sorted(
                d for d in root.iterdir()
                if re.fullmatch(r"step_\d{8}", d.name) and d.is_dir() and not d.is_symlink()
                and int(d.name[5:]) <= progress["step"] and (d / ".metadata").is_file()
            )
            for old in committed[:-keep]:
                shutil.rmtree(old)
    if dist.is_initialized():
        dist.barrier()
    return tuple(x / 2**30 for x in extra)


def load_training(model, optimizer, root, signature):
    marker = json.loads((root / "resume.json").read_text(encoding="utf-8"))
    if marker.get("version") != 2:
        raise ValueError("Legacy checkpoint has no strict resume manifest; restart from stage input")
    if marker["signature"] != signature:
        raise ValueError("Resume arguments, world size or stage changed")
    progress = marker["progress"]
    path = root / f"step_{progress['step']:08d}"
    trainable = _trainable(model)
    _validate_names(trainable, marker["trainable"], "Trainable keys")
    weights, optim = get_state_dict(model, optimizer, options=OPTIONS)
    groups = _groups(optim)
    if groups != marker["param_groups"]:
        raise ValueError("AdamW parameter groups or parameter ordering changed")
    active = marker["active_optimizer"]
    if not active or set(active) - set(trainable):
        raise ValueError("Missing or unexpected active AdamW state")
    meta, names = _metadata(path, weights, active)
    for name, value in weights.items():
        saved = meta.state_dict_metadata[names[name]]
        if saved.size != value.shape or saved.properties.dtype != value.dtype:
            raise ValueError(f"Checkpoint shape/dtype changed for {name}")
    # DCP may silently cast a saved moment into the destination dtype.
    # Validate global DTensor shapes and dtypes before loading any shards.
    for key, parts in meta.planner_data.items():
        if len(parts) == 4 and tuple(parts[:2]) == ("optim", "state"):
            name, slot = parts[2:]
            value = optim["state"][name][slot]
            saved = meta.state_dict_metadata[key]
            if saved.size != value.shape or saved.properties.dtype != value.dtype:
                raise ValueError(f"AdamW shape/dtype changed for {name}.{slot}")
    # get_state_dict materializes Adam tensors for initially unused trainables.
    # Discard those slots: a restarted run must not turn an unused parameter's
    # first future update into its second Adam step.
    optim["state"] = {name: optim["state"][name] for name in active}
    payload = {"model": weights, "optim": optim}
    dcp.load(payload, checkpoint_id=path, planner=dcp.DefaultLoadPlanner(allow_partial_load=False))
    if _groups(payload["optim"]) != groups:
        raise ValueError("Saved AdamW parameter groups do not match the manifest")
    result = set_state_dict(model, optimizer, model_state_dict=payload["model"],
                            optim_state_dict=payload["optim"], options=OPTIONS)
    _validate_names([], result.missing_keys, "Missing model keys")
    _validate_names([], result.unexpected_keys, "Unexpected model keys")
    return progress


def export_model(path):
    """Read only model shards on rank 0, directly to CPU, ignoring AdamW state."""
    meta = dcp.FileSystemReader(path).read_metadata()
    CPU = {}
    for key, parts in meta.planner_data.items():
        if len(parts) == 2 and parts[0] == "model":
            spec = meta.state_dict_metadata[key]
            CPU[parts[1]] = torch.empty(spec.size, dtype=spec.properties.dtype, device="cpu")
    if not CPU or not all(name.startswith("core.") for name in CPU):
        raise ValueError("Expected checkpoint from a StageModel")
    dcp.load({"model": CPU}, checkpoint_id=path, no_dist=True)
    return {k.removeprefix("core."): v for k, v in CPU.items()}
