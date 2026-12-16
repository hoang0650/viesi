"""Train the 36-layer Qwen3 transplant, rejecting 32-layer pilot artifacts."""
import json

from scripts.llama3_to_viesi.common import read_config
from scripts.llama3_to_viesi.distill import main as distill_main

from .transplant_qwen3 import ATTENTION, GLOBAL, TEACHER, config_36


def validate_checkpoint(args):
    cfg = read_config(args.checkpoint)
    ref = config_36()
    fields = ("num_layers", "hidden_dim", "intermediate_size", "vocab_size", "num_heads",
              "latent_dim", "attention_interval", "sliding_window", "attention_qk_norm",
              "static_kv_cache", "ssm_impl", "ssm_expand", "ssm_headdim", "ssm_d_state",
              "tie_embeddings", "use_moe", "use_mod", "use_bitlinear", "ssm_d_conv",
              "use_recurrent_depth", "num_mtp_heads", "enable_safety_guard")
    changed = [field for field in fields if getattr(cfg, field) != getattr(ref, field)]
    if tuple(cfg.global_mla_layer_indices) != GLOBAL:
        changed.append("global_mla_layer_indices")
    if changed:
        raise ValueError(f"Expected the 36-layer Qwen3 transplant; mismatched: {changed}")
    meta = json.loads((args.checkpoint / "transplant.json").read_text(encoding="utf-8"))
    if (meta.get("student_to_teacher") != list(range(36))
            or meta.get("attention_layers") != list(ATTENTION)
            or meta.get("global_layers") != list(GLOBAL)):
        raise ValueError("Checkpoint does not have the one-to-one Qwen3 transplant manifest")
    if (meta.get("teacher") != TEACHER or args.teacher != TEACHER
            or meta.get("revision") != args.teacher_revision):
        raise ValueError("Teacher and revision must match the transplant manifest")


def main(argv=None):
    distill_main(argv, validate_checkpoint=validate_checkpoint)


if __name__ == "__main__":
    main()
