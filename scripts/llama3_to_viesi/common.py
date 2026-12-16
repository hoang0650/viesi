"""Shared architecture and checkpoint contract."""
import json
from pathlib import Path

import torch

from viesi import ViesiConfig, ViesiModel


def make_config(vocab=151936, hidden=4096, layers=32, intermediate=12288,
                heads=32, latent=512, interval=8, global_layers=(15, 31), qk_norm=False):
    return ViesiConfig(
        vocab_size=vocab, hidden_dim=hidden, num_layers=layers,
        intermediate_size=intermediate, num_heads=heads, latent_dim=latent,
        attention_interval=interval, global_mla_layer_indices=global_layers,
        sliding_window=512, static_kv_cache=True, attention_qk_norm=qk_norm,
        ssm_impl="mamba2", ssm_expand=1, ssm_headdim=hidden // heads,
        ssm_d_state=min(128, hidden // heads), use_bitlinear=False,
        quantize_activations=False, tie_embeddings=False, use_mod=False,
        use_moe=False, use_recurrent_depth=False, verifier_loss_weight=0,
    )


def config_dict(config):
    return config.to_dict()


def read_config(path):
    return ViesiConfig.from_dict(json.loads((Path(path) / "viesi_config.json").read_text(encoding="utf-8")))


def load_core(path):
    path = Path(path)
    with torch.device("meta"):
        model = ViesiModel(read_config(path))
    state = torch.load(path / "viesi_weights.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model


def save_core(model, path, state=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / "viesi_weights.pt.incomplete"
    torch.save(model.state_dict() if state is None else state, tmp)
    tmp.replace(path / "viesi_weights.pt")
    tmp_cfg = path / "viesi_config.json.incomplete"
    tmp_cfg.write_text(json.dumps(config_dict(model.config), indent=2), encoding="utf-8")
    tmp_cfg.replace(path / "viesi_config.json")


def layer_map(teacher_layers, student_layers):
    """Preserve both endpoints, skipping uniformly across teacher depth."""
    if teacher_layers < student_layers or student_layers < 2:
        raise ValueError("Unsupported teacher/student depths")
    return [round(i * (teacher_layers - 1) / (student_layers - 1)) for i in range(student_layers)]



def copy_provenance(source, output):
    import shutil
    for name in ("transplant.json", "tokenizer_swap.json"):
        item = Path(source) / name
        if item.is_file():
            shutil.copyfile(item, Path(output) / name)
