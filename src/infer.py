from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
import torch

from model.viesi_model import ViesiConfig, ViesiModel


def load_yaml_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@torch.inference_mode()
def generate_tokens(
    model: ViesiModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 16,
    carry_state: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    model.eval()
    device = next(model.parameters()).device
    cur_ids = prompt_ids.to(device)
    cur_carry = carry_state.to(device) if carry_state is not None else None

    loops_hist = []
    exit_hist = []

    cache = None
    for _ in range(max_new_tokens):
        if cache is None:
            out = model(input_ids=cur_ids, carry_state=cur_carry, use_cache=True)
        else:
            out = model(input_ids=cur_ids[:, -1:], cache=cache, use_cache=True)
        cache = out.cache
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        cur_ids = torch.cat([cur_ids, next_token], dim=1)
        if out.carry_state is not None:
            cur_carry = out.carry_state[:, -1:, :]
        if out.avg_loops is not None:
            loops_hist.append(float(out.avg_loops.cpu()))
        if out.early_exit_rate is not None:
            exit_hist.append(float(out.early_exit_rate.cpu()))

    telemetry = {
        "mean_avg_loops": sum(loops_hist) / len(loops_hist) if loops_hist else 0.0,
        "mean_early_exit_rate": sum(exit_hist) / len(exit_hist) if exit_hist else 0.0,
    }
    return cur_ids, cur_carry, telemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VIESI inference")
    parser.add_argument("--config", type=Path, default=Path("configs/balanced.yaml"))
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_cfg = load_yaml_config(args.config)
    cfg = ViesiConfig.from_dict(raw_cfg)

    model = ViesiModel(cfg).to(device)
    prompt = torch.randint(0, cfg.vocab_size, (1, args.prompt_len), device=device)
    gen_ids, _, telem = generate_tokens(model, prompt, max_new_tokens=args.max_new_tokens)
    print(
        f"generated_shape={tuple(gen_ids.shape)} "
        f"mean_loops={telem['mean_avg_loops']:.2f} "
        f"mean_early_exit={telem['mean_early_exit_rate']:.2f}"
    )


if __name__ == "__main__":
    main()
