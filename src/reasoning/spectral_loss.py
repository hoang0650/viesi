"""Lazy compact regularization for the native, unsharded training path."""
import torch
from torch import nn


class GUESpectralLoss(nn.Module):
    """GUE-inspired local level repulsion on the latent Gram spectrum.

    W has columns for latents, so W.T @ W is only [latent, latent].
    The spacing objective is -log(s**2 * exp(-4*s**2/pi)), up to constants.
    """
    def __init__(self, kind="gue"):
        super().__init__()
        if kind not in ("gue", "orthogonal"):
            raise ValueError("Unknown spectral penalty")
        self.kind = kind

    def forward(self, latent_rows):
        if latent_rows.ndim != 2 or len(latent_rows) < 2:
            raise ValueError("Expected at least two latent rows")
        with torch.autocast(device_type=latent_rows.device.type, enabled=False):
            rows = latent_rows.float()
            gram = rows @ rows.T
            n = len(rows)
            if self.kind == "gue":
                # A nonuniform diagonal separates otherwise repeated eigenvalues.
                jitter = torch.linspace(0, 1e-5, n, device=rows.device)
                try:
                    eigen = torch.linalg.eigvalsh(gram + torch.diag(jitter))
                except torch.linalg.LinAlgError:
                    eigen = None
                if eigen is not None and torch.isfinite(eigen).all():
                    gaps = eigen.diff()
                    s = (gaps / gaps.mean().clamp_min(1e-7)).clamp(1e-4, 32.)
                    return (4 / torch.pi * s.square() - 2 * s.log()).mean()
            return (gram - torch.eye(n, device=gram.device)).square().sum()


def projection_penalty(model, step):
    """The caller owns the one-based optimizer step, including after resume."""
    cfg = model.config
    if cfg.spectral_loss is None:
        return None
    if type(step) is not int or step <= 0:
        raise ValueError("Pass the one-based optimizer_step for spectral_loss")
    if step % cfg.spectral_loss_interval:
        return None
    criterion = GUESpectralLoss(cfg.spectral_loss)
    terms = []
    for i in cfg.global_mla_indices:
        core = model.layers[i]["hybrid"].core
        terms.append(criterion(core.q_kv.weight[-core.kv_latent_dim:]))
    return torch.stack(terms).mean()
