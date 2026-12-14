from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict
import yaml
import torch

from model.viesi_model import ViesiConfig, ViesiModel


def load_yaml_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def train_step(
    model: ViesiModel,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    input_ids = input_ids.to(device)
    labels = labels.to(device)

    amp_enabled = use_bf16 and device.type == "cuda"
    with torch.autocast(device_type=device.type if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_enabled):
        out = model(input_ids=input_ids, labels=labels)
        loss = out.loss

    assert loss is not None
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        "loss": float(loss.detach().cpu()),
        "aux_loss": float(out.aux_loss.detach().cpu()) if out.aux_loss is not None else 0.0,
        "verifier_loss": float(out.verifier_loss.detach().cpu()) if out.verifier_loss is not None else 0.0,
        "avg_loops": float(out.avg_loops.detach().cpu()) if out.avg_loops is not None else 0.0,
        "early_exit_rate": float(out.early_exit_rate.detach().cpu()) if out.early_exit_rate is not None else 0.0,
        "mod_skip_rate": float(out.mod_skip_rate.detach().cpu()) if out.mod_skip_rate is not None else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VIESI prototype")
    parser.add_argument("--config", type=Path, default=Path("configs/balanced.yaml"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_cfg = load_yaml_config(args.config)
    cfg = ViesiConfig.from_dict(raw_cfg)

    model = ViesiModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    for step in range(1, args.steps + 1):
        input_ids = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
        labels = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
        metrics = train_step(
            model=model,
            optimizer=optimizer,
            input_ids=input_ids,
            labels=labels,
            device=device,
            use_bf16=not args.no_bf16,
        )
        print(
            f"step={step}/{args.steps} loss={metrics['loss']:.4f} "
            f"aux={metrics['aux_loss']:.4f} ver={metrics['verifier_loss']:.4f} "
            f"loops={metrics['avg_loops']:.2f} exit={metrics['early_exit_rate']:.2f} "
            f"skip={metrics['mod_skip_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
