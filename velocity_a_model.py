"""Style A: VAE encoder + GRU latent dynamics + per-step payment / state decoders.

Architecture (locked in PROJECT_STATUS.md):

    at-issuance features ──► encoder MLP ──► (mu, logvar) ──► sample z ──► h_0
                                                                          │
                                                                          ▼
                                            GRU (input = t / 60)  ──►  h_1 ──► h_2 ──► ... ──► h_T
                                                                          │              │
                                                                          ▼              ▼
                                                                   payment_decoder  state_decoder
                                                                       (B, 2)        (B, 4)

Per loan we observe payments + state at t1_step and t2_step. Loss = masked
MSE on payments + masked cross-entropy on states + KL(z || N(0, I)).

The GRU hidden-state delta ``Delta h_t = h_t - h_{t-1}`` is the velocity
object: a per-loan, per-month vector that lives in the same space as the
latent and is recoverable per-feature via the encoder Jacobian.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class TrajectoryDataset(Dataset):
    """Wrap a TrajectoryArrays in a torch Dataset. Cheap — just keeps tensors.

    Loan-terms fields (``n_payments``, ``monthly_payment``, ``issued_amount``)
    are exposed for downstream models that need the planned trajectory (e.g.
    Style B's two-state ODE). Style A ignores them.
    """

    def __init__(self, arrays, feature_mean=None, feature_std=None):
        f = arrays.features
        if feature_mean is not None and feature_std is not None:
            f = (f - feature_mean) / feature_std
        self.features = torch.from_numpy(f.astype(np.float32))
        self.t1_step = torch.from_numpy(arrays.t1_step).long()
        self.t2_step = torch.from_numpy(arrays.t2_step).long()
        self.paid_t1 = torch.from_numpy(arrays.paid_t1)
        self.paid_t2 = torch.from_numpy(arrays.paid_t2)
        self.state_t1 = torch.from_numpy(arrays.state_t1).long()
        self.state_t2 = torch.from_numpy(arrays.state_t2).long()
        self.mask_paid_t1 = torch.from_numpy(arrays.mask_paid_t1)
        self.mask_paid_t2 = torch.from_numpy(arrays.mask_paid_t2)
        self.mask_state_t1 = torch.from_numpy(arrays.mask_state_t1)
        self.mask_state_t2 = torch.from_numpy(arrays.mask_state_t2)
        self.n_payments = torch.from_numpy(arrays.n_payments).long()
        self.monthly_payment = torch.from_numpy(arrays.monthly_payment.astype(np.float32))
        self.issued_amount = torch.from_numpy(arrays.issued_amount.astype(np.float32))

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            "features": self.features[idx],
            "t1_step": self.t1_step[idx],
            "t2_step": self.t2_step[idx],
            "paid_t1": self.paid_t1[idx],
            "paid_t2": self.paid_t2[idx],
            "state_t1": self.state_t1[idx],
            "state_t2": self.state_t2[idx],
            "mask_paid_t1": self.mask_paid_t1[idx],
            "mask_paid_t2": self.mask_paid_t2[idx],
            "mask_state_t1": self.mask_state_t1[idx],
            "mask_state_t2": self.mask_state_t2[idx],
            "n_payments": self.n_payments[idx],
            "monthly_payment": self.monthly_payment[idx],
            "issued_amount": self.issued_amount[idx],
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class StyleAConfig:
    feature_dim: int
    latent_dim: int = 32
    hidden_dim: int = 64
    encoder_dim: int = 128
    decoder_dim: int = 64
    n_states: int = 4
    time_scale: float = 60.0   # divisor for time-as-input (months)


class StyleAModel(nn.Module):
    def __init__(self, cfg: StyleAConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.encoder_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.encoder_dim),
            nn.Linear(cfg.encoder_dim, cfg.encoder_dim),
            nn.GELU(),
            nn.Linear(cfg.encoder_dim, 2 * cfg.latent_dim),
        )
        self.h0_proj = nn.Linear(cfg.latent_dim, cfg.hidden_dim)
        self.gru = nn.GRU(input_size=1, hidden_size=cfg.hidden_dim, batch_first=True)
        self.payment_decoder = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.decoder_dim),
            nn.GELU(),
            nn.Linear(cfg.decoder_dim, 2),
        )
        self.state_decoder = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.decoder_dim),
            nn.GELU(),
            nn.Linear(cfg.decoder_dim, cfg.n_states),
        )

    def encode(self, x):
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        # clamp for numerical stability
        logvar = logvar.clamp(min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def roll(self, z, max_steps):
        """Roll the GRU for ``max_steps`` months from z. Returns (B, T+1, H)."""
        B = z.shape[0]
        h0 = self.h0_proj(z).unsqueeze(0)  # (1, B, H)
        if max_steps <= 0:
            return h0.transpose(0, 1)  # (B, 1, H)
        t_vals = torch.arange(1, max_steps + 1, device=z.device, dtype=z.dtype) / self.cfg.time_scale
        inp = t_vals.view(1, -1, 1).expand(B, -1, 1)
        output, _ = self.gru(inp, h0)  # (B, T, H)
        return torch.cat([h0.transpose(0, 1), output], dim=1)  # (B, T+1, H)

    def forward(self, batch):
        x = batch["features"]
        t1 = batch["t1_step"]
        t2 = batch["t2_step"]
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        max_t = int(torch.maximum(t1, t2).max().item())
        hidden = self.roll(z, max_t)  # (B, T+1, H)
        B = x.shape[0]
        idx = torch.arange(B, device=x.device)
        h_t1 = hidden[idx, t1]
        h_t2 = hidden[idx, t2]
        return {
            "pay_t1": self.payment_decoder(h_t1),
            "pay_t2": self.payment_decoder(h_t2),
            "st_t1": self.state_decoder(h_t1),
            "st_t2": self.state_decoder(h_t2),
            "mu": mu,
            "logvar": logvar,
            "hidden": hidden,
        }


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def compute_loss(out, batch, beta_kl: float = 0.01,
                 lambda_pay: float = 1.0, lambda_state: float = 1.0,
                 state_class_weights: torch.Tensor | None = None):
    """Total loss + per-term diagnostics. Uses masks for censoring.

    ``state_class_weights`` is an optional 1-D tensor of length ``n_states``
    applied to the cross-entropy term. Use ``compute_state_class_weights``
    to derive it from the train split.
    """
    pay_t1, pay_t2 = out["pay_t1"], out["pay_t2"]
    st_t1, st_t2 = out["st_t1"], out["st_t2"]
    mu, logvar = out["mu"], out["logvar"]

    # payment MSE summed over (principal, interest) dim, masked, then averaged
    pl_t1 = ((pay_t1 - batch["paid_t1"]) ** 2).sum(dim=1) * batch["mask_paid_t1"]
    pl_t2 = ((pay_t2 - batch["paid_t2"]) ** 2).sum(dim=1) * batch["mask_paid_t2"]
    n_pay = (batch["mask_paid_t1"].sum() + batch["mask_paid_t2"].sum()).clamp(min=1.0)
    pay_loss = (pl_t1.sum() + pl_t2.sum()) / n_pay

    # state CE, masked, optionally class-weighted
    ce_t1 = nn.functional.cross_entropy(
        st_t1, batch["state_t1"].clamp(min=0), reduction="none",
        weight=state_class_weights,
    ) * batch["mask_state_t1"]
    ce_t2 = nn.functional.cross_entropy(
        st_t2, batch["state_t2"].clamp(min=0), reduction="none",
        weight=state_class_weights,
    ) * batch["mask_state_t2"]
    n_state = (batch["mask_state_t1"].sum() + batch["mask_state_t2"].sum()).clamp(min=1.0)
    state_loss = (ce_t1.sum() + ce_t2.sum()) / n_state

    # KL(N(mu, sigma) || N(0, I))
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()

    total = lambda_pay * pay_loss + lambda_state * state_loss + beta_kl * kl
    return total, {
        "pay": float(pay_loss.detach()),
        "state": float(state_loss.detach()),
        "kl": float(kl.detach()),
        "total": float(total.detach()),
    }


# ---------------------------------------------------------------------------
# Train / evaluate loops
# ---------------------------------------------------------------------------


def make_loader(dataset: TrajectoryDataset, batch_size: int, shuffle: bool, num_workers: int = 0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=False, drop_last=False)


def _to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def train_one_epoch(model, loader, optimizer, device, beta_kl=0.01,
                    lambda_pay=1.0, lambda_state=1.0, grad_clip=5.0,
                    state_class_weights: torch.Tensor | None = None):
    model.train()
    agg = {"pay": 0.0, "state": 0.0, "kl": 0.0, "total": 0.0, "n": 0}
    for batch in loader:
        batch = _to_device(batch, device)
        out = model(batch)
        loss, parts = compute_loss(out, batch, beta_kl=beta_kl,
                                   lambda_pay=lambda_pay, lambda_state=lambda_state,
                                   state_class_weights=state_class_weights)
        optimizer.zero_grad()
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        bs = batch["features"].size(0)
        for k in ("pay", "state", "kl", "total"):
            agg[k] += parts[k] * bs
        agg["n"] += bs
    n = agg.pop("n")
    return {k: v / max(n, 1) for k, v in agg.items()}


@torch.no_grad()
def evaluate(model, loader, device, beta_kl=0.01,
             lambda_pay=1.0, lambda_state=1.0,
             state_class_weights: torch.Tensor | None = None):
    model.eval()
    n_states = model.cfg.n_states
    agg = {"pay": 0.0, "state": 0.0, "kl": 0.0, "total": 0.0, "n": 0}
    state_acc_t2_num = 0
    state_acc_t2_den = 0
    state_macro_correct = torch.zeros(n_states)
    state_macro_total = torch.zeros(n_states)
    for batch in loader:
        batch = _to_device(batch, device)
        out = model(batch)
        _, parts = compute_loss(out, batch, beta_kl=beta_kl,
                                lambda_pay=lambda_pay, lambda_state=lambda_state,
                                state_class_weights=state_class_weights)
        bs = batch["features"].size(0)
        for k in ("pay", "state", "kl", "total"):
            agg[k] += parts[k] * bs
        agg["n"] += bs
        pred = out["st_t2"].argmax(dim=1)
        mask = batch["mask_state_t2"].bool()
        state_acc_t2_num += int(((pred == batch["state_t2"]) & mask).sum())
        state_acc_t2_den += int(mask.sum())
        # per-class recall for macro accuracy — only over classes the model emits
        for c in range(n_states):
            target_c = (batch["state_t2"] == c) & mask
            state_macro_correct[c] += int(((pred == c) & target_c).sum())
            state_macro_total[c] += int(target_c.sum())
    n = agg.pop("n")
    out_dict = {k: v / max(n, 1) for k, v in agg.items()}
    out_dict["state_acc_t2"] = state_acc_t2_num / max(state_acc_t2_den, 1)
    recalls = state_macro_correct / state_macro_total.clamp(min=1)
    out_dict["state_macro_recall_t2"] = float(recalls.mean())
    out_dict["per_class_recall_t2"] = recalls.tolist()
    return out_dict


def compute_state_class_weights(state_labels: np.ndarray, scheme: str = "inv_sqrt",
                                 n_states: int = 4,
                                 device: torch.device | None = None) -> torch.Tensor:
    """Class weights for the cross-entropy term.

    ``scheme``: 'inv_sqrt' (1/sqrt(freq), normalized to mean 1) or
    'balanced' (sklearn-style n/(K*count)).
    Labels < 0 (unobserved) are excluded from the counts.
    """
    labels = state_labels[state_labels >= 0]
    counts = np.bincount(labels, minlength=n_states).astype(np.float64)
    counts = np.where(counts > 0, counts, 1.0)
    if scheme == "inv_sqrt":
        w = 1.0 / np.sqrt(counts / counts.sum())
        w = w / w.mean()
    elif scheme == "balanced":
        w = labels.size / (n_states * counts)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    t = torch.tensor(w, dtype=torch.float32)
    if device is not None:
        t = t.to(device)
    return t


if __name__ == "__main__":
    # toy forward pass — confirms shapes and that the GRU vectorization works.
    cfg = StyleAConfig(feature_dim=161)
    model = StyleAModel(cfg)
    B = 8
    fake_batch = {
        "features": torch.randn(B, cfg.feature_dim),
        "t1_step": torch.tensor([5, 10, 20, 30, 0, 12, 50, 7]),
        "t2_step": torch.tensor([60, 80, 100, 120, 30, 60, 110, 50]),
        "paid_t1": torch.rand(B, 2),
        "paid_t2": torch.rand(B, 2),
        "state_t1": torch.randint(0, 4, (B,)),
        "state_t2": torch.randint(0, 4, (B,)),
        "mask_paid_t1": torch.ones(B),
        "mask_paid_t2": torch.ones(B),
        "mask_state_t1": torch.ones(B),
        "mask_state_t2": torch.ones(B),
    }
    out = model(fake_batch)
    print(f"hidden shape: {tuple(out['hidden'].shape)}")
    print(f"pay_t1 shape: {tuple(out['pay_t1'].shape)}")
    print(f"st_t2 shape:  {tuple(out['st_t2'].shape)}")
    loss, parts = compute_loss(out, fake_batch)
    print(f"loss components: {parts}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"total params: {n_params:,}")
