"""Initialize VIESI from the Apache-2.0 Qwen3-8B teacher."""
import argparse
import json
from pathlib import Path

import torch

from .common import layer_map, make_config, save_core
from viesi import ViesiModel


def factor_kv(k, v, rank):
    """One optimal shared input subspace for both GQA projection matrices."""
    joint = torch.cat((k, v), dim=0).float()
    u, s, vh = torch.linalg.svd(joint, full_matrices=False)
    r = min(rank, s.numel())
    down = joint.new_zeros(rank, joint.shape[1])
    up = joint.new_zeros(joint.shape[0], rank)
    down[:r], up[:, :r] = vh[:r], u[:, :r] * s[:r]
    ku, vu = up.split([k.shape[0], v.shape[0]])
    def rel(a, estimate):
        a = a.float()
        return ((a - estimate).norm() / a.norm().clamp_min(1e-12)).item()
    return down, ku, vu, {"k_relative_frobenius": rel(k, ku @ down),
                          "v_relative_frobenius": rel(v, vu @ down)}


def expand_gqa(w, head_size, heads):
    count = w.shape[0] // head_size
    if count == 0 or w.shape[0] % head_size or heads % count:
        raise ValueError("Incompatible GQA projection dimensions")
    return w.reshape(count, head_size, -1).repeat_interleave(heads // count, dim=0).flatten(0, 1)


@torch.no_grad()
def transplant(teacher, cfg, dtype=torch.bfloat16):
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        student = ViesiModel(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
    report = {}
    def put(module, tensor):
        if module.weight.shape != tensor.shape:
            raise ValueError(f"Transplant shape mismatch: {module.weight.shape} != {tensor.shape}")
        module.weight = torch.nn.Parameter(tensor.detach().to(dtype).clone())
    put(student.token_embedding, teacher.model.embed_tokens.weight)
    put(student.lm_head, teacher.lm_head.weight)
    put(student.final_norm, teacher.model.norm.weight)
    mapping = layer_map(len(teacher.model.layers), cfg.num_layers)
    for i, (src_index, dest) in enumerate(zip(mapping, student.layers)):
        src = teacher.model.layers[src_index]
        core = dest["hybrid"].core
        mlp = dest["mod_moe"]
        put(core.norm, src.input_layernorm.weight)
        put(mlp.norm, src.post_attention_layernorm.weight)
        for a, b in (("w1", "gate_proj"), ("w2", "up_proj"), ("w3", "down_proj")):
            put(getattr(mlp.dense, a), getattr(src.mlp, b).weight)
        a = src.self_attn
        q, k, v = (getattr(a, f"{n}_proj").weight for n in "qkv")
        o = a.o_proj.weight
        if dest["hybrid"].use_attention:
            down, ku, vu, stats = factor_kv(k, v, cfg.latent_dim)
            put(core.q_kv, torch.cat((q, down.to(q.dtype))))
            put(core.k_up, expand_gqa(ku, core.head_dim, core.num_heads))
            put(core.v_up, expand_gqa(vu, core.head_dim, core.num_heads))
            put(core.o_proj, o)
            if core.q_norm is not None:
                put(core.q_norm, a.q_norm.weight)
                put(core.k_norm, a.k_norm.weight)
            report[str(i)] = stats
        else:
            # Native VIESI shares B/C across heads, unlike the paper's mixer.
            # Average per-head Q/K, map V into x, and use Q to seed the gate.
            # This is an initialization heuristic, not function-preserving.
            if core.d_inner != cfg.hidden_dim:
                raise ValueError("Native transplant requires ssm_expand=1")
            kv = expand_gqa(k, core.headdim, core.nheads)
            vv = expand_gqa(v, core.headdim, core.nheads)
            def compress(w):
                return w.float().reshape(core.nheads, core.headdim, -1).mean(0)[:core.d_state].to(dtype)
            dt = torch.zeros(core.nheads, cfg.hidden_dim, dtype=dtype)
            put(core.in_proj, torch.cat((vv, q, compress(kv), compress(q), dt)))
            put(core.out_proj, o)
            core.conv_weight.zero_()
            core.conv_weight[..., -1].fill_(1.0)
            core.A_log.zero_()
            # Softplus inverse for half-lives ranging from 16 to 16384 tokens.
            h = torch.logspace(4, 14, core.nheads, base=2)
            core.dt_bias.copy_(torch.expm1(torch.log(torch.tensor(2.0)) / h).log())
    return student.to(dtype=dtype), report


def main(argv=None, *, config_factory=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", default="Qwen/Qwen3-8B")
    p.add_argument("--teacher-revision", required=True, help="Pin a teacher commit or local snapshot")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--architecture-only", action="store_true")
    args = p.parse_args(argv)
    cfg = config_factory() if config_factory else make_config(qk_norm=True)
    if args.architecture_only:
        with torch.device("meta"):
            m = ViesiModel(cfg)
        print(json.dumps({"parameters": sum(p.numel() for p in m.parameters()),
                          "global_layers": cfg.global_mla_layer_indices}))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t = AutoModelForCausalLM.from_pretrained(args.teacher, revision=args.teacher_revision,
                                            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if (t.config.model_type, t.config.hidden_size, t.config.intermediate_size,
            t.config.num_hidden_layers, t.config.num_attention_heads,
            t.config.num_key_value_heads, t.config.vocab_size, t.config.head_dim) != ("qwen3", 4096, 12288, 36, 32, 8, 151936, 128):
        raise ValueError("Unexpected Qwen3-8B teacher architecture")
    cfg.rms_norm_eps = t.config.rms_norm_eps
    m, report = transplant(t, cfg)
    save_core(m, args.output)
    AutoTokenizer.from_pretrained(args.teacher, revision=args.teacher_revision).save_pretrained(args.output)
    manifest = {"teacher": args.teacher, "revision": args.teacher_revision, "svd": report,
                "student_to_teacher": layer_map(t.config.num_hidden_layers, cfg.num_layers),
                "attention_layers": [i for i, block in enumerate(m.layers) if block["hybrid"].use_attention],
                "global_layers": list(cfg.global_mla_layer_indices),
                "parameters": sum(p.numel() for p in m.parameters())}
    (args.output / "transplant.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
