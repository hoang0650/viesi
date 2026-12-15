"""Ablation configs for 0.3.5. This script does not run a benchmark unless ``--run`` is passed.

Variants:
  V0  fast_e1 baseline
  V1  V0 with zeta RoPE tables and zeta init of A_log / dt_bias
  V2  V1 plus the GUE log-gas loss on MLA latent rows (training loss; not inside the depth loop)
  V3  V2 plus verifiable depth. The 1/2 contraction penalty runs only inside that loop.
      The same GUE flag also adds a log-gas term on the statement anchors inside that loop,
      scaled by verifier_loss_weight. fast_e1's weight is 0, so V3 sets it to 0.1.

``fast_e2`` (d_state 32) is not a variant. On an RTX 4090 a smaller state is not
known to be faster than 64; measure it before preferring it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from viesi.model.viesi_model import ViesiConfig, ViesiModel
from viesi.reasoning.riemann_priors import init_mamba2_zeta_, zeta_rope_tables


def load_fast_e1(root: Path) -> ViesiConfig:
    return ViesiConfig.from_yaml(root / "configs" / "fast_e1.yaml")


def build(variant: str, root: Path, seed: int) -> ViesiModel:
    import torch

    torch.manual_seed(seed)
    config = load_fast_e1(root)
    if variant == "V3":
        config.use_recurrent_depth = True
        config.recurrent_depth.max_loops = 4
        config.recurrent_depth.enable_verifiable_depth = True
        config.recurrent_depth.ponder_lambda = 0.5
        config.recurrent_depth.enable_gue_loss = True
        config.recurrent_depth.enable_critical_line_prior = True
        config.verifier_loss_weight = 0.1
    elif variant == "V2":
        config.recurrent_depth.enable_gue_loss = True
    elif variant not in {"V0", "V1"}:
        raise SystemExit(f"unknown variant {variant}")
    model = ViesiModel(config).eval()
    if variant in {"V1", "V2", "V3"}:
        init_mamba2_zeta_(model)
        for module in model.modules():
            rope = getattr(module, "zeta_rope", None)
            if rope is False and hasattr(module, "head_dim"):
                # Initial table only. Attention grows it to the positions the forward uses.
                cos, sin = zeta_rope_tables(module.head_dim, max_pos=module.sliding_window + 1)
                module.rope_cos = cos
                module.rope_sin = sin
                module.zeta_rope = True
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe or optionally run 0.3.5 ablations")
    parser.add_argument("--variant", default="V0", choices=["V0", "V1", "V2", "V3"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", action="store_true", help="Construct the model and print its parameter count")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(f"variant={args.variant} seed={args.seed} run={args.run}")
    if not args.run:
        print("not running a benchmark; pass --run to construct the model only")
        return
    model = build(args.variant, root, args.seed)
    print("parameters", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
