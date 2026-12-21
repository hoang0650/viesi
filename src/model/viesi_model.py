from __future__ import annotations

import json
import math
from copy import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.checkpoint import checkpoint

from .hybrid_block import HybridBlock, HybridBlockConfig
from .mod_moe import MoDAndMoEBlock, MoDAndMoEConfig
from .recurrent_depth import RecurrentDepthConfig, RecurrentDepthOutput, RecurrentHiddenSpaceDepthLoop


@dataclass
class ViesiCache:
    """Incremental state. SSM rows are ``[B, D]``; attention rows are latent KV."""

    hybrid: List[Optional[torch.Tensor]]
    mod_scores: List[Optional[torch.Tensor]]
    anchor_scores: Optional[torch.Tensor] = None


_LONG_CONTEXT_KEYS = (
    "long_context_rope", "rope_theta", "global_rope_theta", "yarn_factor",
    "yarn_beta_fast", "yarn_beta_slow", "yarn_original_context", "global_kv_dtype",
    "global_retrieval_heads", "global_retrieval_scale",
)

_SPECTRAL_KEYS = (
    "spectral_rope", "spectral_rope_dim", "spectral_rope_scale", "complex_ssm",
    "spectral_loss", "spectral_loss_interval", "spectral_loss_weight",
)


@dataclass
class ViesiConfig:
    vocab_size: int = 32000
    hidden_dim: int = 768
    num_layers: int = 16
    attention_interval: int = 8
    sliding_window: int = 512
    latent_dim: int = 128
    num_heads: int = 12
    tie_embeddings: bool = True
    use_bitlinear: bool = True
    weight_bits: float = 1.58
    act_bits: int = 8
    bitlinear_eps: float = 1e-5
    dropout: float = 0.0
    use_recurrent_depth: bool = True
    verifier_loss_weight: float = 0.1
    mod_moe: MoDAndMoEConfig = field(default_factory=lambda: MoDAndMoEConfig(hidden_dim=768))
    recurrent_depth: RecurrentDepthConfig = field(default_factory=lambda: RecurrentDepthConfig(hidden_dim=768))
    # Aliases accepted by the 0.3.1 tests and the owner's refactor.
    hidden_size: Optional[int] = None
    num_hidden_layers: Optional[int] = None
    kv_latent_dim: Optional[int] = None
    intermediate_size: Optional[int] = None
    num_experts: Optional[int] = None
    top_k: Optional[int] = None
    max_loops: Optional[int] = None
    bit_mode: Optional[str] = None
    ssm_d_state: Optional[int] = None
    ssm_impl: str = "diagonal"
    ssm_expand: int = 2
    ssm_headdim: int = 64
    ssm_d_conv: int = 4
    use_mod: bool = True
    use_moe: bool = True
    quantize_activations: bool = True
    prefill_chunk_size: int = 8192
    static_kv_cache: bool = False
    global_mla_layer_idx: Optional[int] = None
    global_mla_layer_indices: tuple[int, ...] = ()
    rms_norm_eps: Optional[float] = None
    attention_qk_norm: bool = False
    num_mtp_heads: int = 0
    enable_safety_guard: bool = False
    safety_guard_layer_idx: Optional[int] = None
    # The layerwise checkpoint and unscaled Stage 2 used no Qwen RoPE.
    long_context_rope: bool = False
    rope_theta: float = 1_000_000.0
    global_rope_theta: float = 25_000_000.0
    yarn_factor: float = 32.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    yarn_original_context: int = 32768
    global_kv_dtype: str = "native"
    global_retrieval_heads: int = 0
    global_retrieval_scale: float = 1.0
    spectral_rope: Optional[str] = None
    spectral_rope_dim: int = 8
    spectral_rope_scale: float = 1.0
    complex_ssm: Optional[str] = None
    spectral_loss: Optional[str] = None
    spectral_loss_interval: int = 32
    spectral_loss_weight: float = 0.01

    def validate_long_context(self):
        local_depth = self.recurrent_depth.enable_contraction_exit or self.recurrent_depth.enable_fixed_depth
        if (self.spectral_rope or self.complex_ssm or self.spectral_loss or local_depth) and (
                self.use_mod or (self.use_recurrent_depth and not local_depth)):
            raise ValueError("Causal spectral trials require use_mod=False and token-local or disabled depth")
        if self.spectral_rope not in (None, "standard", "random", "zeta"):
            raise ValueError("Unknown spectral_rope")
        if self.spectral_rope and (self.long_context_rope or not self.global_mla_indices):
            raise ValueError("spectral_rope needs Global MLA without long_context_rope")
        if self.complex_ssm not in (None, "standard", "zeta") or (
                self.complex_ssm and (self.ssm_impl != "mamba2" or self.attention_interval == 1)):
            raise ValueError("complex_ssm requires Mamba-2 and standard or zeta frequencies")
        if self.spectral_loss not in (None, "gue", "orthogonal") or (self.spectral_loss and (
                not self.global_mla_indices or self.latent_dim < 2 or self.recurrent_depth.enable_gue_loss
                or type(self.spectral_loss_interval) is not int or self.spectral_loss_interval < 1
                or not math.isfinite(self.spectral_loss_weight) or self.spectral_loss_weight <= 0)):
            raise ValueError("Invalid spectral_loss, cadence or Global MLA configuration")
        if (type(self.global_retrieval_heads) is not int
                or not 0 <= self.global_retrieval_heads <= self.num_heads
                or (self.global_retrieval_heads and not self.global_mla_indices)):
            raise ValueError("global_retrieval_heads must fit the configured Global MLA layers")
        if (type(self.global_retrieval_scale) not in (int, float)
                or not math.isfinite(self.global_retrieval_scale) or self.global_retrieval_scale <= 0
                or (not self.global_retrieval_heads and self.global_retrieval_scale != 1)):
            raise ValueError("global_retrieval_scale requires retrieval heads and a finite positive gain")
        if self.global_kv_dtype not in ("native", "fp8"):
            raise ValueError("global_kv_dtype must be 'native' or 'fp8'")
        if not isinstance(self.long_context_rope, bool):
            raise ValueError("long_context_rope must be a boolean")
        if not (all(math.isfinite(x) for x in (self.rope_theta, self.global_rope_theta,
                self.yarn_factor, self.yarn_beta_fast, self.yarn_beta_slow))
                and min(self.rope_theta, self.global_rope_theta) > 1
                and self.yarn_factor >= 1 and self.yarn_beta_fast > self.yarn_beta_slow > 0
                and isinstance(self.yarn_original_context, int) and self.yarn_original_context > 0):
            raise ValueError("Invalid RoPE base, YaRN factor, beta range or original context")
        if self.long_context_rope and self.hidden_dim % (2 * self.num_heads):
            raise ValueError("Qwen rotary head width must be even")

    def __post_init__(self) -> None:
        if self.hidden_size is not None:
            self.hidden_dim = int(self.hidden_size)
        if self.num_hidden_layers is not None:
            self.num_layers = int(self.num_hidden_layers)
        if self.kv_latent_dim is not None:
            self.latent_dim = int(self.kv_latent_dim)
        if self.bit_mode is not None:
            mode = self.bit_mode.strip().lower()
            if mode in {"1.58bit", "1.58", "ternary"}:
                self.weight_bits = 1.58
                self.use_bitlinear = True
            elif mode in {"fp", "fp16", "fp32", "none", "16bit", "bf16"}:
                self.weight_bits = 16.0
                self.use_bitlinear = False
            else:
                self.weight_bits = float(mode.replace("bit", ""))
                self.use_bitlinear = self.weight_bits < 16.0
        if self.num_experts is not None:
            self.mod_moe.num_experts = int(self.num_experts)
        if self.top_k is not None:
            self.mod_moe.top_k = int(self.top_k)
        if self.intermediate_size is not None and self.hidden_dim > 0:
            self.mod_moe.expert_ffn_mult = float(self.intermediate_size) / float(self.hidden_dim)
        if self.max_loops is not None:
            self.recurrent_depth.max_loops = int(self.max_loops)
            if int(self.max_loops) <= 0:
                self.use_recurrent_depth = False
        self.validate_long_context()
        if not self.use_recurrent_depth and (
                self.recurrent_depth.enable_contraction_exit or self.recurrent_depth.enable_fixed_depth):
            raise ValueError("The selected depth policy requires use_recurrent_depth")
        self.global_mla_layer_indices = tuple(self.global_mla_layer_indices)
        if len(set(self.global_mla_layer_indices)) != len(self.global_mla_layer_indices):
            raise ValueError('Duplicate Global MLA indices')
        if self.global_mla_layer_idx is not None and self.global_mla_layer_indices:
            raise ValueError('Use singular or plural Global MLA setting, not both')
        for i in self.global_mla_indices:
            if not (0 <= i < self.num_layers and self.attention_interval > 0
                    and (i + 1) % self.attention_interval == 0):
                raise ValueError("global_mla_layer_idx must be a zero-based MLA layer index")
        if self.num_mtp_heads or self.enable_safety_guard:
            raise ValueError("This runtime requires a checkpoint without auxiliary draft or guard heads")
        self.mod_moe.hidden_dim = self.hidden_dim
        self.mod_moe.use_bitlinear = self.use_bitlinear
        self.mod_moe.weight_bits = self.weight_bits
        self.mod_moe.act_bits = self.act_bits
        self.mod_moe.eps = self.bitlinear_eps
        self.mod_moe.dropout = self.dropout
        self.mod_moe.use_mod = self.use_mod
        self.mod_moe.use_moe = self.use_moe
        self.mod_moe.quantize_activations = self.quantize_activations
        self.recurrent_depth.hidden_dim = self.hidden_dim
        self.recurrent_depth.dropout = self.dropout

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ViesiConfig":
        m = dict(data.get("model", {}))
        mm = dict(data.get("mod_moe", {}))
        rd = dict(data.get("recurrent_depth", {}))
        hidden_dim = int(m.get("hidden_dim", m.get("hidden_size", 768)))
        dropout = float(m.get("dropout", 0.0))
        use_bitlinear = bool(m.get("use_bitlinear", True))
        weight_bits = float(m.get("weight_bits", 1.58))
        act_bits = int(m.get("act_bits", 8))
        eps = float(m.get("bitlinear_eps", 1e-5))
        use_mod = bool(m.get("use_mod", mm.get("use_mod", True)))
        use_moe = bool(m.get("use_moe", mm.get("use_moe", True)))
        quantize_activations = bool(m.get("quantize_activations", mm.get("quantize_activations", True)))
        ssm_state = m.get("ssm_d_state", m.get("d_state"))
        mm.setdefault("hidden_dim", hidden_dim)
        mm.setdefault("use_bitlinear", use_bitlinear)
        mm.setdefault("weight_bits", weight_bits)
        mm.setdefault("act_bits", act_bits)
        mm.setdefault("eps", eps)
        mm.setdefault("dropout", dropout)
        rd_enabled = bool(rd.pop("enabled", True))
        verifier_loss_weight = float(rd.pop("verifier_loss_weight", 0.1))
        rd.pop("latent_carry_over", None)
        rd.setdefault("hidden_dim", hidden_dim)
        rd.setdefault("dropout", dropout)
        known_mm = {k: v for k, v in mm.items() if k in MoDAndMoEConfig.__dataclass_fields__}
        known_rd = {k: v for k, v in rd.items() if k in RecurrentDepthConfig.__dataclass_fields__}
        return cls(
            vocab_size=int(m.get("vocab_size", 32000)),
            hidden_dim=hidden_dim,
            num_layers=int(m.get("num_layers", m.get("num_hidden_layers", 16))),
            attention_interval=int(m.get("attention_interval", 8)),
            sliding_window=int(m.get("sliding_window", 512)),
            latent_dim=int(m.get("latent_dim", m.get("kv_latent_dim", 128))),
            num_heads=int(m.get("num_heads", 12)),
            tie_embeddings=bool(m.get("tie_embeddings", True)),
            use_bitlinear=use_bitlinear,
            weight_bits=weight_bits,
            act_bits=act_bits,
            bitlinear_eps=eps,
            dropout=dropout,
            use_recurrent_depth=rd_enabled,
            verifier_loss_weight=verifier_loss_weight,
            mod_moe=MoDAndMoEConfig(**known_mm),
            recurrent_depth=RecurrentDepthConfig(**known_rd),
            ssm_impl=str(m.get("ssm_impl", "diagonal")),
            ssm_expand=int(m.get("ssm_expand", 2)),
            ssm_headdim=int(m.get("ssm_headdim", 64)),
            ssm_d_conv=int(m.get("ssm_d_conv", 4)),
            ssm_d_state=None if ssm_state is None else int(ssm_state),
            use_mod=use_mod,
            use_moe=use_moe,
            quantize_activations=quantize_activations,
            prefill_chunk_size=int(m.get("prefill_chunk_size", m.get("chunk_size", 8192))),
            static_kv_cache=bool(m.get("static_kv_cache", str(m.get("ssm_impl", "diagonal")) == "mamba2")),
            global_mla_layer_idx=m.get("global_mla_layer_idx"),
            global_mla_layer_indices=tuple(m.get("global_mla_layer_indices", ())),
            **{key: m[key] for key in _LONG_CONTEXT_KEYS + _SPECTRAL_KEYS if key in m},
            rms_norm_eps=m.get("rms_norm_eps"),
            attention_qk_norm=bool(m.get("attention_qk_norm", False)),
            intermediate_size=m.get("intermediate_size"),
            num_mtp_heads=int(m.get("num_mtp_heads", 0)),
            enable_safety_guard=bool(m.get("enable_safety_guard", False)),
            safety_guard_layer_idx=m.get("safety_guard_layer_idx"),
        )

    @property
    def global_mla_indices(self):
        return ((self.global_mla_layer_idx,) if self.global_mla_layer_idx is not None
                else self.global_mla_layer_indices)

    def to_dict(self):
        """Native schema shared by training, DCP sidecars and inference."""
        model = asdict(self)
        moe = model.pop("mod_moe")
        recurrent = model.pop("recurrent_depth")
        # Older DCP signatures and serialized sidecars must stay byte-identical.
        for key in _SPECTRAL_KEYS:
            if model[key] == self.__dataclass_fields__[key].default:
                model.pop(key)
        for key in ("enable_contraction_exit", "enable_fixed_depth", "contraction_threshold"):
            if key in recurrent and recurrent[key] == RecurrentDepthConfig.__dataclass_fields__[key].default:
                recurrent.pop(key)
        recurrent["enabled"] = self.use_recurrent_depth
        recurrent["verifier_loss_weight"] = self.verifier_loss_weight
        return {"model": model, "mod_moe": moe, "recurrent_depth": recurrent}

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "ViesiConfig":
        with Path(yaml_path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})


@dataclass
class ViesiOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    verifier_loss: Optional[torch.Tensor] = None
    carry_state: Optional[torch.Tensor] = None
    avg_loops: Optional[torch.Tensor] = None
    early_exit_rate: Optional[torch.Tensor] = None
    active_anchor_rate: Optional[torch.Tensor] = None
    mod_skip_rate: Optional[torch.Tensor] = None
    cache: Optional[ViesiCache] = None
    depth_output: Optional[RecurrentDepthOutput] = None


class ViesiModel(nn.Module):
    """Hybrid SSM/MLA backbone, MoD+MoE, and recurrent latent depth.

    Pass ``use_cache=True`` to get a `ViesiCache`. The next forward can then take
    only the new tokens plus that cache; the last-position logits match a full
    forward of the concatenated sequence.
    """

    def __init__(self, config: ViesiConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self._ngram_memory = None
        d = config.hidden_dim
        self.token_embedding = nn.Embedding(config.vocab_size, d)
        self.drop = nn.Dropout(config.dropout)
        hb_cfg = HybridBlockConfig(
            hidden_dim=d,
            sliding_window=config.sliding_window,
            latent_dim=config.latent_dim,
            num_heads=config.num_heads,
            use_bitlinear=config.use_bitlinear,
            weight_bits=config.weight_bits,
            act_bits=config.act_bits,
            dropout=config.dropout,
            eps=config.bitlinear_eps,
            quantize_activations=config.quantize_activations,
            ssm_impl=config.ssm_impl,
            d_state=64 if config.ssm_d_state is None else int(config.ssm_d_state),
            d_conv=config.ssm_d_conv,
            expand=config.ssm_expand,
            headdim=config.ssm_headdim,
            static_kv_cache=config.static_kv_cache,
        )
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "hybrid": HybridBlock(
                            hb_cfg,
                            use_attention=(
                                config.attention_interval > 0 and ((i + 1) % config.attention_interval == 0)
                            ),
                        ),
                        "mod_moe": MoDAndMoEBlock(config.mod_moe),
                    }
                )
                for i in range(config.num_layers)
            ]
        )
        if config.attention_qk_norm:
            for layer in self.layers:
                block = layer['hybrid']
                if block.use_attention:
                    block.core.enable_qk_norm(config.rms_norm_eps or 1e-6)
        for i in config.global_mla_indices:
            self.layers[i]["hybrid"].core.use_global_mla = True
        self.configure_long_context()
        for i, layer in enumerate(self.layers):
            block = layer["hybrid"]
            if config.spectral_rope and i in config.global_mla_indices:
                block.core.enable_spectral_rope(kind=config.spectral_rope, dim=config.spectral_rope_dim,
                                                scale=config.spectral_rope_scale)
            if config.complex_ssm and not block.use_attention:
                block.core.enable_complex_state(kind=config.complex_ssm)
        self.recurrent_depth = (
            RecurrentHiddenSpaceDepthLoop(config.recurrent_depth) if config.use_recurrent_depth else None
        )
        self.final_norm = nn.RMSNorm(d)
        self.lm_head = None if config.tie_embeddings else nn.Linear(d, config.vocab_size, bias=False)
        if config.rms_norm_eps is not None:
            for module in self.modules():
                if isinstance(module, nn.RMSNorm):
                    module.eps = float(config.rms_norm_eps)

    def configure_ngram_memory(self, *, gain=0., order=4, window=36, min_matches=1,
                               continuation_gain=0., copy_gain=0., latest=False):
        """Opt into a CPU inference prior on the final Global MLA layer.

        This is a runtime override, never a checkpoint or training setting.
        A positive copy_gain adds supported attention mass to source-token logits.
        Use gain=0 to disable it and start a fresh cache after any change.
        """
        from .ngram_memory import NGramMemory

        if gain and not self.config.global_retrieval_heads:
            raise ValueError("N-gram memory needs Global MLA retrieval heads")
        if gain and self.config.use_mod:
            raise ValueError("Chunk-wide MoD routing does not guarantee causal n-gram reads")
        if (continuation_gain or copy_gain or latest) and not gain:
            raise ValueError("Continuation and copy biases require an enabled n-gram reader")
        self._ngram_memory = (NGramMemory(gain, order, window, min_matches, continuation_gain, copy_gain, latest)
                              if gain else None)

    def configure_long_context(self, **options):
        """Update runtime options before prefill. Start a fresh cache after changing them."""
        from .long_rope import LongRoPE

        cfg = copy(self.config)
        for name, value in options.items():
            if name not in _LONG_CONTEXT_KEYS:
                raise ValueError(f"Unknown long-context option: {name}")
            setattr(cfg, name, value)
        cfg.validate_long_context()
        local = LongRoPE(cfg.rope_theta)
        global_rope = LongRoPE(cfg.global_rope_theta, cfg.yarn_factor, cfg.yarn_beta_fast,
                               cfg.yarn_beta_slow, cfg.yarn_original_context)
        for layer in self.layers:
            block = layer["hybrid"]
            if block.use_attention:
                mla = block.core
                rope = global_rope if mla.use_global_mla else local
                mla.rotary = rope if cfg.long_context_rope else None
                if mla.use_global_mla:
                    mla.global_kv_dtype = cfg.global_kv_dtype
                    mla.global_retrieval_heads = cfg.global_retrieval_heads
                    mla.global_retrieval_scale = cfg.global_retrieval_scale
        if options:
            self.config = cfg

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Fill ``dt_bias`` and fused ``q_kv`` when an older checkpoint omits them."""
        incoming = dict(state_dict)
        current = self.state_dict()
        for key, value in current.items():
            if key.endswith(".dt_bias") and key not in incoming:
                incoming[key] = value.detach().clone()
            if key.endswith(".q_kv.weight") and key not in incoming:
                prefix = key[: -len("q_kv.weight")]
                query = incoming.get(prefix + "q_proj.weight")
                latent = incoming.get(prefix + "kv_down.weight")
                if query is not None and latent is not None:
                    incoming[key] = torch.cat((query, latent), dim=0)
        try:
            return super().load_state_dict(incoming, strict=strict, assign=assign)
        except TypeError:
            return super().load_state_dict(incoming, strict=strict)

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    @property
    def ssm_backend(self) -> str:
        """Active SSM kernel: ``mamba_ssm``, ``fla``, or ``pytorch``."""
        if self.config.ssm_impl != "mamba2":
            return "pytorch"
        if self.config.complex_ssm:
            return "pytorch_complex"
        from .mamba2_block import active_ssm_backend

        return active_ssm_backend()

    def _readout(self, h):
        if self.lm_head is not None:
            return self.lm_head(h)
        return F.linear(h, self.token_embedding.weight)

    def prefill(
        self,
        input_ids: torch.Tensor,
        chunk_size: Optional[int] = None,
        num_logits_to_keep: int = 1,
        cache: Optional[ViesiCache] = None,
        carry_state: Optional[torch.Tensor] = None,
    ) -> ViesiOutput:
        """Run the prompt in chunks so activations stay O(chunk), carrying SSM and window state.

        Only chunks overlapping the requested suffix materialize logits. Greedy
        generation requests one row, even when the last chunk is short.
        """
        size = self.config.prefill_chunk_size if chunk_size is None else chunk_size
        length = input_ids.shape[1]
        if length == 0:
            raise ValueError('prefill requires at least one token')
        if size is None or size <= 0 or length <= size:
            return self.forward(
                input_ids,
                carry_state=carry_state,
                cache=cache,
                use_cache=True,
                num_logits_to_keep=num_logits_to_keep,
            )
        out: Optional[ViesiOutput] = None
        fresh = cache is None
        suffix_start = 0 if num_logits_to_keep is None else length - max(0, num_logits_to_keep)
        logits = []
        for start in range(0, length, size):
            end = min(start + size, length)
            keep = max(0, end - max(start, suffix_start))
            out = self.forward(
                input_ids[:, start:end],
                carry_state=carry_state if start == 0 else None,
                cache=cache,
                use_cache=True,
                num_logits_to_keep=keep,
                _prefill_start=start if fresh else None,
            )
            cache = out.cache
            if keep:
                logits.append(out.logits)
        assert out is not None
        if len(logits) > 1:
            out.logits = torch.cat(logits, dim=1)
        return out

    def decode_one_token(self, input_ids: torch.Tensor, cache: ViesiCache) -> ViesiOutput:
        """One cached token. Shapes stay ``(B, 1)``; this path does not sync the host."""
        return self.forward(input_ids, cache=cache, use_cache=True, num_logits_to_keep=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        carry_state: Optional[torch.Tensor] = None,
        anchor_mask: Optional[torch.Tensor] = None,
        cache: Optional[ViesiCache] = None,
        use_cache: bool = False,
        num_logits_to_keep: Optional[int] = None,
        *,
        _prefill_start: Optional[int] = None,
        optimizer_step: Optional[int] = None,
    ) -> ViesiOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids [B, T], got {tuple(input_ids.shape)}")
        use_cache = use_cache or cache is not None
        h = self.drop(self.token_embedding(input_ids))
        anchor_ref = h
        total_aux = torch.zeros((), device=h.device, dtype=torch.float32)
        skip_rates = []
        n_layers_now = len(self.layers)
        if use_cache and cache is not None:
            hybrid_slots = cache.hybrid
            score_slots = cache.mod_scores
        elif use_cache:
            hybrid_slots = [None] * n_layers_now
            score_slots = [None] * n_layers_now
        else:
            hybrid_slots = None
            score_slots = None
        ckpt = self.gradient_checkpointing and self.training and not use_cache
        reader = max(self.config.global_mla_indices, default=-1)
        memory = self._ngram_memory
        previous = hybrid_slots[reader] if reader >= 0 and cache is not None else None
        context = None
        if memory is not None:
            if (self.training or torch.is_grad_enabled() or input_ids.device.type != "cpu"
                    or labels is not None or not self.config.global_retrieval_heads):
                raise ValueError("N-gram memory requires CPU evaluation without gradients and with retrieval heads")
            keep = input_ids.size(1)
            if (reader == n_layers_now - 1 and num_logits_to_keep is not None
                    and not self.config.use_mod and not self.config.use_moe
                    and not self.config.use_recurrent_depth and not self.config.enable_safety_guard):
                keep = min(keep, max(0, num_logits_to_keep))
            context = memory.prepare(input_ids, previous, keep)
            if memory.copy_gain and num_logits_to_keep is not None:
                context.copy_from = context.tokens.size(1) - max(0, num_logits_to_keep)
        elif previous is not None and previous.ngram_history is not None:
            raise ValueError("Start a fresh cache after disabling n-gram memory")

        for i, layer in enumerate(self.layers):
            past_h = None if hybrid_slots is None else hybrid_slots[i]
            past_s = None if score_slots is None else score_slots[i]
            if context is not None and i == reader:
                result = layer["hybrid"](h, cache=past_h, use_cache=use_cache, ngram=context)
                if use_cache:
                    h, hybrid_slots[i] = result
                    mm_out = layer["mod_moe"](h, score_cache=past_s, use_cache=True)
                    score_slots[i] = mm_out.mod_scores
                else:
                    mm_out = layer["mod_moe"](result)
            elif ckpt:
                h = checkpoint(layer["hybrid"], h, use_reentrant=False)
                mm_out = layer["mod_moe"](h)
            elif use_cache:
                h, present_h = layer["hybrid"](h, cache=past_h, use_cache=True,
                                                 prefill_start=_prefill_start)
                mm_out = layer["mod_moe"](h, score_cache=past_s, use_cache=True)
                hybrid_slots[i] = present_h
                score_slots[i] = mm_out.mod_scores
            else:
                h = layer["hybrid"](h)
                mm_out = layer["mod_moe"](h)
            h = mm_out.hidden_states
            total_aux = total_aux + mm_out.aux_loss
            skip_rates.append(mm_out.mod_skip_rate)

        n_layers = max(1, len(self.layers))
        avg_aux_loss = total_aux / n_layers
        avg_skip_rate = torch.stack(skip_rates).mean() if skip_rates else torch.zeros((), device=h.device)

        verifier_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        next_carry: Optional[torch.Tensor] = None
        avg_loops = torch.zeros((), device=h.device, dtype=torch.float32)
        early_exit_rate = torch.zeros((), device=h.device, dtype=torch.float32)
        active_anchor_rate = torch.zeros((), device=h.device, dtype=torch.float32)
        depth_out: Optional[RecurrentDepthOutput] = None
        anchor_scores = None
        if self.recurrent_depth is not None:
            past_anchor = None if cache is None else cache.anchor_scores
            depth_out = self.recurrent_depth(
                hidden_states=h,
                carry_state=carry_state,
                anchor_mask=anchor_mask,
                h_anchor_ref=anchor_ref,
                anchor_score_cache=past_anchor,
                use_cache=use_cache,
            )
            h = depth_out.hidden_states
            next_carry = depth_out.carry_state
            avg_loops = depth_out.avg_loops
            early_exit_rate = depth_out.early_exit_rate
            active_anchor_rate = depth_out.active_anchor_rate
            verifier_loss = depth_out.verifier_loss
            anchor_scores = depth_out.anchor_scores

        h_logits = h
        if labels is None and num_logits_to_keep is not None and num_logits_to_keep <= 0:
            logits = h_logits.new_empty(h_logits.shape[0], 0, self.config.vocab_size)
        else:
            if labels is None and num_logits_to_keep is not None and num_logits_to_keep > 0:
                h_logits = h_logits[:, -num_logits_to_keep :]
            h_norm = self.final_norm(h_logits)
            logits = self._readout(h_norm)
            if context is not None and context.options.copy_gain:
                context.add_copy_logits(logits)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
            loss = (
                ce_loss
                + avg_aux_loss.to(dtype=ce_loss.dtype)
                + self.config.verifier_loss_weight * verifier_loss.to(dtype=ce_loss.dtype)
            )
            # GUE is its own term so a zero verifier weight does not drop it.
            if self.training and self.config.spectral_loss:
                from ..reasoning.spectral_loss import projection_penalty

                penalty = projection_penalty(self, optimizer_step)
                if penalty is not None:
                    loss = loss + self.config.spectral_loss_weight * penalty
            # The contraction prior stays inside verifier_loss and needs that weight.
            if self.training and self.config.recurrent_depth.enable_gue_loss:
                from viesi.reasoning.riemann_priors import gue_log_gas_loss

                for layer in self.layers:
                    core = layer["hybrid"].core
                    weight = getattr(getattr(core, "q_kv", None), "weight", None)
                    latent_dim = getattr(core, "kv_latent_dim", 0)
                    if weight is not None and latent_dim:
                        loss = loss + gue_log_gas_loss(weight[-int(latent_dim) :])

        out_cache = None
        if use_cache:
            if cache is None:
                out_cache = ViesiCache(hybrid=hybrid_slots, mod_scores=score_slots, anchor_scores=anchor_scores)
            else:
                cache.anchor_scores = anchor_scores
                out_cache = cache
        return ViesiOutput(
            logits=logits,
            loss=loss,
            aux_loss=avg_aux_loss,
            verifier_loss=verifier_loss,
            carry_state=next_carry,
            avg_loops=avg_loops,
            early_exit_rate=early_exit_rate,
            active_anchor_rate=active_anchor_rate,
            mod_skip_rate=avg_skip_rate,
            cache=out_cache,
            depth_output=depth_out,
        )


def mark_cache_static(cache: Optional[ViesiCache]) -> None:
    """Tell ``torch.compile`` that cache storage is fixed, so decode can capture a CUDA graph."""
    if cache is None:
        return
    try:
        from torch._dynamo import mark_static_address
    except Exception:
        return

    def visit(obj: object) -> None:
        if torch.is_tensor(obj):
            mark_static_address(obj)
            return
        if isinstance(obj, (tuple, list)):
            for part in obj:
                visit(part)
            return
        for name in ("k", "v", "slots", "cache_pos", "cache_seqlens"):
            tensor = getattr(obj, name, None)
            if torch.is_tensor(tensor):
                mark_static_address(tensor)

    for item in (cache.hybrid, cache.mod_scores, cache.anchor_scores):
        visit(item)


def compile_decode_step(step, *, preserve_bf16_rounding: bool = False):
    """Compile one full decode graph and keep eager bf16 cast boundaries on CUDA."""
    if preserve_bf16_rounding:
        from torch._inductor import list_mode_options, list_options

        if "emulate_precision_casts" in list_options():
            options = dict(list_mode_options("reduce-overhead"), emulate_precision_casts=True)
            return torch.compile(step, options=options, fullgraph=True)
    return torch.compile(step, mode="reduce-overhead", fullgraph=True)


class ViesiClient:
    """High-level ``import viesi`` client. ``generate`` decodes with the state cache."""

    def __init__(self, model: ViesiModel, device: Optional[torch.device] = None) -> None:
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()

    @classmethod
    def from_config(cls, config: Union[ViesiConfig, Dict[str, Any]], device: Optional[str] = None) -> "ViesiClient":
        cfg = config if isinstance(config, ViesiConfig) else ViesiConfig.from_dict(config)
        target = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls(ViesiModel(cfg), device=target)

    @classmethod
    def from_preset(
        cls,
        preset: str = "balanced",
        configs_dir: Union[str, Path] = "configs",
        device: Optional[str] = None,
    ) -> "ViesiClient":
        path = Path(configs_dir) / f"{preset}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Preset config not found: {path}")
        return cls.from_config(ViesiConfig.from_yaml(path), device=device)

    @classmethod
    def load_checkpoint(cls, checkpoint_dir: Union[str, Path], device: Optional[str] = None) -> "ViesiClient":
        ckpt_dir = Path(checkpoint_dir)
        cfg_file = ckpt_dir / "viesi_config.json"
        weights_file = ckpt_dir / "viesi_weights.pt"
        if not cfg_file.exists() or not weights_file.exists():
            raise FileNotFoundError(f"Missing viesi_config.json or viesi_weights.pt in {ckpt_dir}")
        cfg = ViesiConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))
        model = ViesiModel(cfg)
        model.load_state_dict(torch.load(weights_file, map_location="cpu"))
        target = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model, device=target)

    def save_checkpoint(self, checkpoint_dir: Union[str, Path]) -> Path:
        out_dir = Path(checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = self.model.config.to_dict()
        (out_dir / "viesi_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        torch.save(self.model.state_dict(), out_dir / "viesi_weights.pt")
        return out_dir

    def fit_step(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        *,
        optimizer_step: Optional[int] = None,
    ) -> Dict[str, float]:
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        out = self.model(input_ids=input_ids.to(self.device), labels=labels.to(self.device),
                         optimizer_step=optimizer_step)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()
        self.model.eval()
        return {
            "loss": float(out.loss.detach().cpu()),
            "aux_loss": float(out.aux_loss.detach().cpu()) if out.aux_loss is not None else 0.0,
            "verifier_loss": float(out.verifier_loss.detach().cpu()) if out.verifier_loss is not None else 0.0,
        }

    def lookup_records(self, history, keys, *, record, query, separator, eos, max_new_tokens):
        """Opt-in closed-world lookup. Return None on absence, generated IDs on a hit.

        Each row of history contains delimited records. Keys may span multiple
        tokens. An incomplete generation has no trailing EOS and is left intact.
        """
        from .ngram_memory import record_support

        memory = self.model._ngram_memory
        if (memory is None or not memory.latest or keys.ndim != 2 or memory.order != keys.size(1) + 1
                or torch.device(self.device).type != "cpu" or max_new_tokens < 1):
            raise ValueError("Use CPU latest memory with order equal to key width + 1")
        if query in (record, separator, eos) or keys.eq(query).any():
            raise ValueError("Reserve a distinct query token")
        hits = record_support(history, keys, record=record, separator=separator, eos=eos)
        rows = hits.nonzero().flatten()
        result = [None] * len(history)
        if rows.numel():
            q = keys[rows]
            prompt = torch.cat((history[rows], q.new_full((len(q), 1), query), q,
                                q.new_full((len(q), 1), separator)), dim=1)
            tokens = self.generate(prompt, max_new_tokens=max_new_tokens)["token_ids"]
            for row, ids in zip(rows.tolist(), tokens[:, prompt.size(1):].tolist()):
                result[row] = ids[:ids.index(eos) + 1] if eos in ids else ids
        return result

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        carry_state: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        compile_decode: bool = False,
        num_logits_to_keep: int = 1,
    ) -> Dict[str, Any]:
        """Greedy decode. Prefill is chunked; each new token uses the cache.

        ``compile_decode`` wraps ``decode_one_token`` in ``torch.compile(..., mode='reduce-overhead')``,
        which captures a CUDA graph on GPU. It is off by default.
        """
        self.model.eval()
        ids = input_ids.to(self.device)
        prompt_carry = carry_state.to(self.device) if carry_state is not None else None
        loops: List[torch.Tensor] = []
        exits: List[torch.Tensor] = []
        step = self.model.decode_one_token
        if compile_decode and use_cache:
            step = compile_decode_step(
                step, preserve_bf16_rounding=self.device.type == "cuda"
                and self.model.token_embedding.weight.dtype == torch.bfloat16,
            )
        with torch.inference_mode():
            if use_cache:
                out = self.model.prefill(
                    ids,
                    num_logits_to_keep=num_logits_to_keep,
                    carry_state=prompt_carry,
                )
            else:
                out = self.model(input_ids=ids, carry_state=prompt_carry, use_cache=False)
            if out.avg_loops is not None:
                loops.append(out.avg_loops.detach())
            if out.early_exit_rate is not None:
                exits.append(out.early_exit_rate.detach())
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            cache = out.cache
            if compile_decode and use_cache:
                mark_cache_static(cache)
            new_tokens = None
            if max_new_tokens > 0:
                new_tokens = torch.empty(ids.shape[0], max_new_tokens, dtype=ids.dtype, device=ids.device)
                new_tokens[:, 0] = next_tok[:, 0]
            for step_i in range(1, max(0, max_new_tokens)):
                if use_cache and cache is not None:
                    out = step(next_tok, cache)
                    cache = out.cache
                else:
                    ids = torch.cat((ids, next_tok), dim=1)
                    out = self.model(input_ids=ids, use_cache=False)
                if out.avg_loops is not None:
                    loops.append(out.avg_loops.detach())
                if out.early_exit_rate is not None:
                    exits.append(out.early_exit_rate.detach())
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                new_tokens[:, step_i] = next_tok[:, 0]
            if max_new_tokens <= 0:
                generated = ids
                last_carry = prompt_carry
            else:
                generated = torch.cat((input_ids.to(self.device), new_tokens), dim=1)
                last_carry = out.carry_state
                if last_carry is not None and last_carry.ndim == 3 and last_carry.shape[1] != 1:
                    last_carry = last_carry[:, -1:, :].contiguous()
        mean_loops = float(torch.stack(loops).mean().cpu()) if loops else 0.0
        mean_exit = float(torch.stack(exits).mean().cpu()) if exits else 0.0
        return {
            "token_ids": generated,
            "carry_state": last_carry,
            "mean_avg_loops": mean_loops,
            "mean_early_exit_rate": mean_exit,
        }
