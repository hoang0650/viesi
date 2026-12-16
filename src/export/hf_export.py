from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch
import yaml
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

if __package__ == "viesi.export":
    from ..model.viesi_model import ViesiConfig, ViesiModel
    from ..security.pqc_artifact import PqcArtifactSigner
else:
    from model.viesi_model import ViesiConfig, ViesiModel
    from security.pqc_artifact import PqcArtifactSigner


class ViesiHFConfig(PretrainedConfig):
    """Hugging Face PretrainedConfig wrapper for VIESI."""

    model_type = "viesi"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_dim: int = 768,
        num_layers: int = 16,
        attention_interval: int = 8,
        sliding_window: int = 512,
        latent_dim: int = 128,
        num_heads: int = 12,
        tie_word_embeddings: bool = True,
        use_bitlinear: bool = True,
        weight_bits: float = 1.58,
        act_bits: int = 8,
        bitlinear_eps: float = 1e-5,
        dropout: float = 0.0,
        use_recurrent_depth: bool = True,
        verifier_loss_weight: float = 0.1,
        max_loops: int = 3,
        early_exit_delta_threshold: float = 0.015,
        early_exit_consistency_threshold: float = 0.95,
        anchor_trigger_rate_target: float = 0.35,
        shared_weights: bool = True,
        use_verifier: bool = True,
        compile_step: bool = False,
        num_experts: int = 8,
        top_k: int = 2,
        expert_ffn_mult: float = 2.0,
        mod_keep_ratio: float = 0.75,
        router_aux_loss_weight: float = 0.01,
        mod_aux_loss_weight: float = 0.01,
        **kwargs: Any,
    ) -> None:
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.attention_interval = attention_interval
        self.sliding_window = sliding_window
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.use_bitlinear = use_bitlinear
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.bitlinear_eps = bitlinear_eps
        self.dropout = dropout
        self.use_recurrent_depth = use_recurrent_depth
        self.verifier_loss_weight = verifier_loss_weight
        self.max_loops = max_loops
        self.early_exit_delta_threshold = early_exit_delta_threshold
        self.early_exit_consistency_threshold = early_exit_consistency_threshold
        self.anchor_trigger_rate_target = anchor_trigger_rate_target
        self.shared_weights = shared_weights
        self.use_verifier = use_verifier
        self.compile_step = compile_step
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_ffn_mult = expert_ffn_mult
        self.mod_keep_ratio = mod_keep_ratio
        self.router_aux_loss_weight = router_aux_loss_weight
        self.mod_aux_loss_weight = mod_aux_loss_weight

    @classmethod
    def from_viesi_config(cls, cfg: ViesiConfig) -> "ViesiHFConfig":
        return cls(
            native_config=cfg.to_dict(),
            vocab_size=cfg.vocab_size,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            attention_interval=cfg.attention_interval,
            sliding_window=cfg.sliding_window,
            latent_dim=cfg.latent_dim,
            num_heads=cfg.num_heads,
            tie_word_embeddings=cfg.tie_embeddings,
            use_bitlinear=cfg.use_bitlinear,
            bitlinear_eps=cfg.bitlinear_eps,
            dropout=cfg.dropout,
            use_recurrent_depth=cfg.use_recurrent_depth,
            verifier_loss_weight=cfg.verifier_loss_weight,
            max_loops=cfg.recurrent_depth.max_loops,
            early_exit_delta_threshold=cfg.recurrent_depth.early_exit_delta_threshold,
            early_exit_consistency_threshold=cfg.recurrent_depth.early_exit_consistency_threshold,
            anchor_trigger_rate_target=cfg.recurrent_depth.anchor_trigger_rate_target,
            shared_weights=cfg.recurrent_depth.shared_weights,
            use_verifier=cfg.recurrent_depth.use_verifier,
            compile_step=cfg.recurrent_depth.compile_step,
            num_experts=cfg.mod_moe.num_experts,
            top_k=cfg.mod_moe.top_k,
            expert_ffn_mult=cfg.mod_moe.expert_ffn_mult,
            mod_keep_ratio=cfg.mod_moe.mod_keep_ratio,
            router_aux_loss_weight=cfg.mod_moe.router_aux_loss_weight,
            mod_aux_loss_weight=cfg.mod_moe.mod_aux_loss_weight,
        )

    def to_viesi_config(self) -> ViesiConfig:
        if getattr(self, "native_config", None) is not None:
            return ViesiConfig.from_dict(self.native_config)
        raw = {
            "model": {
                "vocab_size": self.vocab_size,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "attention_interval": self.attention_interval,
                "sliding_window": self.sliding_window,
                "latent_dim": self.latent_dim,
                "num_heads": self.num_heads,
                "tie_embeddings": self.tie_word_embeddings,
                "use_bitlinear": self.use_bitlinear,
                "weight_bits": self.weight_bits,
                "act_bits": self.act_bits,
                "bitlinear_eps": self.bitlinear_eps,
                "dropout": self.dropout,
            },
            "mod_moe": {
                "num_experts": self.num_experts,
                "top_k": self.top_k,
                "expert_ffn_mult": self.expert_ffn_mult,
                "mod_keep_ratio": self.mod_keep_ratio,
                "router_aux_loss_weight": self.router_aux_loss_weight,
                "mod_aux_loss_weight": self.mod_aux_loss_weight,
                "use_bitlinear": self.use_bitlinear,
                "dropout": self.dropout,
            },
            "recurrent_depth": {
                "enabled": self.use_recurrent_depth,
                "verifier_loss_weight": self.verifier_loss_weight,
                "max_loops": self.max_loops,
                "early_exit_delta_threshold": self.early_exit_delta_threshold,
                "early_exit_consistency_threshold": self.early_exit_consistency_threshold,
                "anchor_trigger_rate_target": self.anchor_trigger_rate_target,
                "shared_weights": self.shared_weights,
                "use_verifier": self.use_verifier,
                "compile_step": self.compile_step,
                "dropout": self.dropout,
            },
        }
        return ViesiConfig.from_dict(raw)


class ViesiForCausalLM(PreTrainedModel, GenerationMixin):
    """Hugging Face PreTrainedModel + GenerationMixin wrapper around ViesiModel."""

    config_class = ViesiHFConfig
    _tied_weights_keys = ["model.token_embedding.weight"]

    def __init__(self, config: ViesiHFConfig) -> None:
        super().__init__(config)
        self.model = ViesiModel(config.to_viesi_config())
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value) -> None:
        self.model.token_embedding = value

    def get_output_embeddings(self):
        return self.model.lm_head

    def set_output_embeddings(self, new_embeddings) -> None:
        self.model.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        _ = attention_mask
        out = self.model(input_ids=input_ids, labels=labels)
        return CausalLMOutputWithPast(
            loss=out.loss,
            logits=out.logits,
        )


def _extract_state_dict(checkpoint_path: Optional[Path]) -> Optional[Dict[str, torch.Tensor]]:
    if checkpoint_path is None:
        return None
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        return ckpt
    raise ValueError(f"Unsupported checkpoint structure in {checkpoint_path}")


def _copy_custom_code_for_trust_remote_code(
    out_dir: Path,
    model_src_dir: Path,
    security_src_dir: Path,
) -> None:
    custom_pkg_dir = out_dir / "viesi_custom"
    custom_model_dir = custom_pkg_dir / "model"
    custom_sec_dir = custom_pkg_dir / "security"
    custom_model_dir.mkdir(parents=True, exist_ok=True)
    custom_sec_dir.mkdir(parents=True, exist_ok=True)

    for py_file in model_src_dir.glob("*.py"):
        shutil.copy2(py_file, custom_model_dir / py_file.name)
    for py_file in security_src_dir.glob("*.py"):
        shutil.copy2(py_file, custom_sec_dir / py_file.name)


def export_viesi_to_hf(
    config_path: Path,
    output_dir: Path,
    checkpoint_path: Optional[Path] = None,
    tokenizer_dir: Optional[Path] = None,
    dtype: torch.dtype = torch.bfloat16,
    safe_serialization: bool = True,
    sign_pqc: bool = False,
    pqc_algorithm: str = "ML-DSA-65",
    pqc_key_id: str = "viesi-pqc-key-01",
    pqc_secret_key: bytes = b"viesi-export-secret-key",
) -> Path:
    """Export VIESI into a Hugging Face-compatible directory with config.json and weights."""
    with config_path.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    base_viesi_cfg = ViesiConfig.from_dict(raw_cfg)
    # Apply weight_bits from raw model section if present
    model_section = raw_cfg.get("model", {})
    hf_cfg = ViesiHFConfig.from_viesi_config(base_viesi_cfg)
    if "weight_bits" in model_section:
        hf_cfg.weight_bits = float(model_section["weight_bits"])
    if "act_bits" in model_section:
        hf_cfg.act_bits = int(model_section["act_bits"])

    hf_model = ViesiForCausalLM(hf_cfg)

    state_dict = _extract_state_dict(checkpoint_path)
    if state_dict is not None:
        # Support both raw ViesiModel state_dict keys and prefixed 'model.' keys
        has_model_prefix = any(k.startswith("model.") for k in state_dict.keys())
        target_module = hf_model if has_model_prefix else hf_model.model
        missing, unexpected = target_module.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[warn] Missing keys when loading checkpoint: {len(missing)}")
        if unexpected:
            print(f"[warn] Unexpected keys when loading checkpoint: {len(unexpected)}")

    hf_model = hf_model.to(dtype=dtype).eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config.json and model weights (model.safetensors if safetensors installed, else pytorch_model.bin)
    try:
        hf_model.save_pretrained(output_dir, safe_serialization=safe_serialization)
    except Exception as exc:
        print(f"[warn] save_pretrained(..., safe_serialization={safe_serialization}) fell back: {exc}")
        hf_cfg.save_pretrained(output_dir)
        weights_name = "model.safetensors" if safe_serialization else "pytorch_model.bin"
        torch.save(hf_model.state_dict(), output_dir / weights_name)

    if tokenizer_dir is not None and tokenizer_dir.exists():
        for item in tokenizer_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, output_dir / item.name)

    src_root = Path(__file__).resolve().parents[1]
    _copy_custom_code_for_trust_remote_code(
        out_dir=output_dir,
        model_src_dir=src_root / "model",
        security_src_dir=src_root / "security",
    )

    manifest: Dict[str, Any] = {
        "architecture": "VIESIForCausalLM",
        "model_type": "viesi",
        "dtype": str(dtype).replace("torch.", ""),
        "source_config": str(config_path),
        "source_checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "files": sorted([p.name for p in output_dir.iterdir() if p.is_file()]),
    }
    manifest_path = output_dir / "viesi_export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if sign_pqc:
        signer = PqcArtifactSigner(algorithm=pqc_algorithm, key_id=pqc_key_id)
        for weight_file in ("model.safetensors", "pytorch_model.bin", "config.json"):
            target_file = output_dir / weight_file
            if target_file.exists():
                bundle = signer.sign_bytes(
                    payload=target_file.read_bytes(),
                    secret_key=pqc_secret_key,
                    extra_meta={"file": weight_file},
                )
                sig_out = output_dir / f"{weight_file}.pqc.json"
                sig_out.write_text(json.dumps(bundle.to_dict(), indent=2), encoding="utf-8")

    return output_dir


def _parse_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = dtype_str.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    return mapping[key]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export VIESI model and config.json into Hugging Face transformers format"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/balanced.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("export/viesi-hf"))
    parser.add_argument("--dtype", type=str, default="float32", choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"])
    parser.add_argument("--no-safetensors", action="store_true")
    parser.add_argument("--sign-pqc", action="store_true")
    parser.add_argument("--pqc-algorithm", type=str, default="ML-DSA-65")
    parser.add_argument("--pqc-key-id", type=str, default="viesi-pqc-key-01")
    args = parser.parse_args()

    out = export_viesi_to_hf(
        config_path=args.config,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        dtype=_parse_dtype(args.dtype),
        safe_serialization=not args.no_safetensors,
        sign_pqc=args.sign_pqc,
        pqc_algorithm=args.pqc_algorithm,
        pqc_key_id=args.pqc_key_id,
    )
    print(f"Exported VIESI Hugging Face model to: {out}")


if __name__ == "__main__":
    main()
