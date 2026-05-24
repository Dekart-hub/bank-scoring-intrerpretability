"""Style B — literal veloVI port for credit dynamics.

Two-state ODE on (cumulative planned principal, cumulative actual principal):

    du/dτ = α        (deterministic planned trajectory)
    ds/dτ = β·u − γ·s

where τ = t / NrOfScheduledPayments is normalized time (τ=1 at the loan's
original maturity), and α, β, γ are non-negative rates. We fix α = 1 by the
normalization (u(τ) = τ, the planned principal accrues linearly in τ). The
borrower-specific (β, γ) are predicted from at-issuance features via a small
MLP encoder.

Closed-form solution (s(0) = 0, linear u):

    s(τ) = (β/γ)·τ − (β/γ²) · (1 − exp(−γ·τ))

For numerical stability with small γ we use ``-torch.expm1(-γτ)`` for
``(1 − exp(−γτ))``, which avoids catastrophic cancellation. The β → 0,
γ → 0 limit gives s(τ) → β·τ²/2 (quadratic catch-up).

Targets ``paid_t1`` and ``paid_t2`` are already normalized by ``issued_amount``
in ``bondora_trajectories.standardize_payments``, so s(τ) lives in
the same scale.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class StyleBConfig:
    feature_dim: int
    encoder_dim: int = 128
    log_param_min: float = -6.0   # clamp for log_beta / log_gamma to avoid blow-up
    log_param_max: float = 4.0


class StyleBModel(nn.Module):
    def __init__(self, cfg: StyleBConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.encoder_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.encoder_dim),
            nn.Linear(cfg.encoder_dim, cfg.encoder_dim),
            nn.GELU(),
            nn.Linear(cfg.encoder_dim, 2),  # (log_beta, log_gamma)
        )

    def encode(self, x):
        params = self.encoder(x)
        log_beta = params[..., 0].clamp(min=self.cfg.log_param_min, max=self.cfg.log_param_max)
        log_gamma = params[..., 1].clamp(min=self.cfg.log_param_min, max=self.cfg.log_param_max)
        beta = torch.exp(log_beta)
        gamma = torch.exp(log_gamma)
        return beta, gamma

    @staticmethod
    def s_of_tau(beta, gamma, tau):
        """Closed-form s(τ) = β/γ · τ − β/γ² · (1 − exp(−γ·τ))."""
        gtau = gamma * tau
        one_minus_exp = -torch.expm1(-gtau)  # numerically stable for small gtau
        return (beta / gamma) * tau - (beta / (gamma * gamma)) * one_minus_exp

    def forward(self, batch):
        x = batch["features"]
        beta, gamma = self.encode(x)
        npay = batch["n_payments"].clamp(min=1).float()
        tau_t1 = batch["t1_step"].float() / npay
        tau_t2 = batch["t2_step"].float() / npay
        return {
            "s_t1": self.s_of_tau(beta, gamma, tau_t1),
            "s_t2": self.s_of_tau(beta, gamma, tau_t2),
            "beta": beta,
            "gamma": gamma,
            "tau_t1": tau_t1,
            "tau_t2": tau_t2,
        }


# ---------------------------------------------------------------------------
# Loss + train / eval loops
# ---------------------------------------------------------------------------


def compute_loss_b(out, batch):
    """MSE on cumulative paid principal at t1 and t2 (mask-aware)."""
    s_t1, s_t2 = out["s_t1"], out["s_t2"]
    target_t1 = batch["paid_t1"][:, 0]   # principal-only
    target_t2 = batch["paid_t2"][:, 0]
    m_t1 = batch["mask_paid_t1"]
    m_t2 = batch["mask_paid_t2"]
    loss_t1 = ((s_t1 - target_t1) ** 2) * m_t1
    loss_t2 = ((s_t2 - target_t2) ** 2) * m_t2
    n = (m_t1.sum() + m_t2.sum()).clamp(min=1.0)
    total = (loss_t1.sum() + loss_t2.sum()) / n
    parts = {
        "mse_t1": float(loss_t1.sum() / m_t1.sum().clamp(min=1.0)),
        "mse_t2": float(loss_t2.sum() / m_t2.sum().clamp(min=1.0)),
        "total": float(total),
    }
    return total, parts


def _to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def train_one_epoch_b(model, loader, optimizer, device, grad_clip=5.0):
    model.train()
    agg = {"mse_t1": 0.0, "mse_t2": 0.0, "total": 0.0, "n": 0}
    for batch in loader:
        batch = _to_device(batch, device)
        out = model(batch)
        loss, parts = compute_loss_b(out, batch)
        optimizer.zero_grad()
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        bs = batch["features"].size(0)
        for k in ("mse_t1", "mse_t2", "total"):
            agg[k] += parts[k] * bs
        agg["n"] += bs
    n = agg.pop("n")
    return {k: v / max(n, 1) for k, v in agg.items()}


@torch.no_grad()
def evaluate_b(model, loader, device):
    """Returns mean MSE per anchor, residual stats, and (β, γ) summary."""
    model.eval()
    agg = {"mse_t1": 0.0, "mse_t2": 0.0, "total": 0.0, "n": 0}
    res_t1, res_t2 = [], []
    betas, gammas = [], []
    for batch in loader:
        batch = _to_device(batch, device)
        out = model(batch)
        _, parts = compute_loss_b(out, batch)
        bs = batch["features"].size(0)
        for k in ("mse_t1", "mse_t2", "total"):
            agg[k] += parts[k] * bs
        agg["n"] += bs
        res_t1.append((out["s_t1"] - batch["paid_t1"][:, 0]).cpu())
        res_t2.append((out["s_t2"] - batch["paid_t2"][:, 0]).cpu())
        betas.append(out["beta"].cpu())
        gammas.append(out["gamma"].cpu())
    n = agg.pop("n")
    out_dict = {k: v / max(n, 1) for k, v in agg.items()}
    res_t1 = torch.cat(res_t1).numpy()
    res_t2 = torch.cat(res_t2).numpy()
    betas = torch.cat(betas).numpy()
    gammas = torch.cat(gammas).numpy()
    out_dict["rmse_t1"] = float(np.sqrt((res_t1 ** 2).mean()))
    out_dict["rmse_t2"] = float(np.sqrt((res_t2 ** 2).mean()))
    out_dict["beta_median"] = float(np.median(betas))
    out_dict["gamma_median"] = float(np.median(gammas))
    return out_dict, {"res_t1": res_t1, "res_t2": res_t2, "beta": betas, "gamma": gammas}


def make_loader_b(dataset, batch_size, shuffle, num_workers=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=False, drop_last=False)


if __name__ == "__main__":
    # toy forward pass: confirm closed-form math and shapes
    cfg = StyleBConfig(feature_dim=161)
    model = StyleBModel(cfg)
    B = 8
    fake_batch = {
        "features": torch.randn(B, cfg.feature_dim),
        "t1_step": torch.tensor([5, 10, 20, 30, 0, 12, 50, 7]),
        "t2_step": torch.tensor([60, 80, 100, 120, 30, 60, 110, 50]),
        "paid_t1": torch.rand(B, 2),
        "paid_t2": torch.rand(B, 2),
        "mask_paid_t1": torch.ones(B),
        "mask_paid_t2": torch.ones(B),
        "n_payments": torch.tensor([12, 24, 36, 48, 60, 72, 84, 96]),
        "monthly_payment": torch.ones(B),
        "issued_amount": torch.ones(B),
    }
    out = model(fake_batch)
    print(f"s_t1 shape: {tuple(out['s_t1'].shape)}")
    print(f"beta range: [{out['beta'].min():.4f}, {out['beta'].max():.4f}]")
    print(f"gamma range: [{out['gamma'].min():.4f}, {out['gamma'].max():.4f}]")
    print(f"tau_t1: {out['tau_t1'].tolist()}")
    print(f"tau_t2: {out['tau_t2'].tolist()}")
    loss, parts = compute_loss_b(out, fake_batch)
    print(f"loss: {parts}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")

    # quick sanity: check s(τ) at τ=0 is 0
    z = torch.zeros(B)
    s0 = StyleBModel.s_of_tau(out["beta"], out["gamma"], z)
    print(f"max |s(τ=0)|: {s0.abs().max():.6f}  (should be ~0)")

    # check small-γ limit: s(τ) ≈ β·τ²/2
    small_gamma = torch.full((B,), 1e-4)
    beta_test = torch.ones(B)
    tau_test = torch.full((B,), 1.0)
    s_small = StyleBModel.s_of_tau(beta_test, small_gamma, tau_test)
    expected = beta_test * tau_test ** 2 / 2  # = 0.5
    print(f"small-γ check: s(1)={s_small.mean():.4f}, expected ≈ {expected.mean():.4f}")
