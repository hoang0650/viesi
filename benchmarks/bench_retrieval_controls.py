"""Small matched CPU controls for causal key/value binding. No checkpoint or network needed."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F

from scripts.llama3_to_viesi.common import make_config
from viesi import ViesiModel
from viesi.model.long_rope import LongRoPE
from viesi.model.mamba2_block import reset_ssm_backend_cache
from viesi.model.mod_moe import _ExpertFFN


VARIANTS = ("transformer", "mamba2", "mamba2_mha", "viesi", "viesi_rope")
WIDTH, HEADS, VOCAB = 24, 4, 32
TRAIN_LENGTH, BATCH = 48, 16


class FullAttention(nn.Module):
    """Reference causal MHA with uncompressed K/V and absolute rotary offsets."""

    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(WIDTH, eps=1e-6)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.qnorm = nn.RMSNorm(WIDTH // HEADS, eps=1e-6)
        self.knorm = nn.RMSNorm(WIDTH // HEADS, eps=1e-6)
        self.rope = LongRoPE(1e6)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x, kv_cache=None, use_cache=False, *, prefill_start=None):
        q, k, v = (t.unflatten(-1, (HEADS, -1)).transpose(1, 2)
                   for t in self.qkv(self.norm(x)).chunk(3, -1))
        offset = 0 if kv_cache is None else kv_cache[0].shape[2]
        q, k = self.rope(self.qnorm(q), offset), self.rope(self.knorm(k), offset)
        if kv_cache is not None:
            k, v = (torch.cat((old, new), 2) for old, new in zip(kv_cache, (k, v)))
        mask = None
        if offset and q.shape[2] > 1:
            mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool).tril(offset)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=not offset)
        result = x + self.out(a.transpose(1, 2).flatten(2))
        return (result, (k, v.contiguous())) if use_cache else result


def build(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    interval = {"transformer": 1, "mamba2": 0}.get(variant, 2)
    mla = variant.startswith("viesi")
    cfg = make_config(VOCAB, WIDTH, 4, 48, HEADS, 8, interval, (3,) if mla else (), True)
    cfg.rms_norm_eps, cfg.sliding_window = 1e-6, 8
    model = ViesiModel(cfg)
    if variant == "viesi_rope":
        model.configure_long_context(long_context_rope=True, global_rope_theta=1e6, yarn_factor=1.)
    for layer in model.layers:
        mixer = layer["hybrid"]
        if mixer.use_attention and not mla:
            mixer.core = FullAttention()
        # Match trainable parameters per layer, with no unused padding parameters.
        inner = (56 if mla else 48) if mixer.use_attention else 49
        layer["mod_moe"].dense = _ExpertFFN(WIDTH, inner / WIDTH)
    return model


def examples(generator, batch, length):
    """Four distinct keys and values. Swap two values to reverse the required answer."""
    ids = torch.randint(16, VOCAB, (batch, length), generator=generator)
    keys = torch.rand(batch, 4, generator=generator).argsort(1)
    values = torch.rand(batch, 8, generator=generator).argsort(1)[:, :4] + 4
    starts = torch.arange(4) * (length // 5) + 1
    ids[:, starts], ids[:, starts + 1] = keys, values
    idx = torch.arange(batch)
    chosen = torch.randint(4, (batch,), generator=generator)
    ids[:, -1] = keys[idx, chosen]
    other = (chosen + 1) % 4
    swapped = ids.clone()
    swapped[idx, starts[chosen] + 1] = values[idx, other]
    swapped[idx, starts[other] + 1] = values[idx, chosen]
    requery = ids.clone()
    requery[:, -1] = keys[idx, other]
    return ids, values[idx, chosen], swapped, requery, values[idx, other]


def tensor_bytes(obj):
    if isinstance(obj, torch.Tensor):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(map(tensor_bytes, obj.values()))
    if isinstance(obj, (list, tuple)):
        return sum(map(tensor_bytes, obj))
    return tensor_bytes(vars(obj)) if hasattr(obj, "__dict__") else 0


@torch.inference_mode()
def evaluate(model, length):
    rng = torch.Generator().manual_seed(711000 + length)
    ids, y, swapped, requery, other = examples(rng, 128, length)
    pred, alt, asked = (model(x, num_logits_to_keep=1).logits[:, 0].argmax(-1)
                        for x in (ids, swapped, requery))
    prefill, decode = [], []
    for _ in range(11):
        start = perf_counter()
        out = model.prefill(ids[:1])
        prefill.append(perf_counter() - start)
        cache_bytes = tensor_bytes(out.cache.hybrid)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        start = perf_counter()
        model.decode_one_token(token, out.cache)
        decode.append(perf_counter() - start)
    return dict(length=length, trials=len(y), correct=int((pred == y).sum()),
                both_correct=int(((pred == y) & (alt == other)).sum()),
                # A fixed-slot copier cannot pass the changed-query control.
                all_three_correct=int(((pred == y) & (alt == other) & (asked == other)).sum()),
                prediction_changed=int((pred != alt).sum()), cache_bytes=cache_bytes,
                prefill_ms=round(1000 * median(prefill[1:]), 3),
                cached_step_ms=round(1000 * median(decode[1:]), 3))


def run(variant, seed, steps):
    torch.manual_seed(seed)
    model = build(variant)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, foreach=False)
    rng = torch.Generator().manual_seed(1000 + seed)
    elapsed = []
    for _ in range(steps):
        ids, target, *_ = examples(rng, BATCH, TRAIN_LENGTH)
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(ids, num_logits_to_keep=1).logits[:, 0], target).backward()
        opt.step()
        elapsed.append(perf_counter() - start)
    model.eval()
    return dict(variant=variant, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                train_tokens=steps * BATCH * TRAIN_LENGTH,
                train_tok_s=round(BATCH * TRAIN_LENGTH / median(elapsed[5:])),
                optimizer_state_bytes=tensor_bytes(dict(opt.state)),
                evaluations=[evaluate(model, n) for n in (TRAIN_LENGTH, 2 * TRAIN_LENGTH)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=160)
    args = parser.parse_args(argv)
    if args.steps <= 5:
        parser.error("At least six steps required for warm-up")
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    reset_ssm_backend_cache()
    torch.set_num_threads(1)
    rows = [run(variant, seed, args.steps) for seed in (11, 29) for variant in VARIANTS]
    if len({row["parameters"] for row in rows}) != 1:
        raise RuntimeError("Unmatched parameter counts")
    result = dict(device="cpu", threads=1, dtype="float32", torch_version=torch.__version__,
                  steps=args.steps, train_length=TRAIN_LENGTH, batch=BATCH, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
