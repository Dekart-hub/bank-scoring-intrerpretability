"""Per-loan trajectory tensors for the velocity-direction style A model.

Given a joined+stated Bondora DataFrame (from ``bondora_loader.load_joined`` +
``bondora_states.apply_states``), produce dense numpy arrays the latent-ODE /
GRU model can consume directly.

Per loan we emit:
    features        at-issuance feature vector (encoder input)
    n_payments      number of scheduled monthly payments (max GRU horizon)
    monthly_payment planned per-month principal-equivalent payment
    issued_amount   loan principal (for normalizing payment targets)
    t1_step         integer month at which the 2021 observation lands
    t2_step         integer month at which the 2026 observation lands
    paid_t1         (principal_paid, interest_paid) cumulative observed at t1
    paid_t2         same at t2
    state_t1        UnifiedState integer at t1   (NaN -> mask)
    state_t2        UnifiedState integer at t2
    mask_paid_t1    1 if paid_t1 observed (not NaN), else 0
    mask_paid_t2    1 if paid_t2 observed
    mask_state_t1   1 if state_t1 observed
    mask_state_t2   1 if state_t2 observed

Feature schema is held by the ``TrajectoryBuilder``: fit on train, transform
val and test with the same imputation medians and one-hot category sets.

Run this module directly to print sanity stats on a stratified split.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

NUMERIC_FEATURES = (
    "Amount", "Interest", "LoanDuration", "MonthlyPayment", "AppliedAmount",
    "Age", "NrOfDependants",
    "IncomeFromPrincipalEmployer", "IncomeFromPension",
    "IncomeFromFamilyAllowance", "IncomeFromSocialWelfare",
    "IncomeFromLeavePay", "IncomeFromChildSupport", "IncomeOther", "IncomeTotal",
    "ExistingLiabilities", "LiabilitiesTotal", "RefinanceLiabilities",
    "DebtToIncome", "FreeCash", "MonthlyPaymentDay",
    "NoOfPreviousLoansBeforeLoan", "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
)

CATEGORICAL_FEATURES = (
    "Country", "Gender", "MaritalStatus", "Education", "EmploymentStatus",
    "HomeOwnershipType", "VerificationType", "OccupationArea", "UseOfLoan",
    "Rating", "LanguageCode",
)

UNKNOWN = "__unknown__"


@dataclass
class TrajectoryArrays:
    """Numpy arrays ready to push into PyTorch tensors."""
    features: np.ndarray            # (N, F)
    feature_names: list[str]
    n_payments: np.ndarray          # (N,) int
    monthly_payment: np.ndarray     # (N,) float
    issued_amount: np.ndarray       # (N,) float
    t1_step: np.ndarray             # (N,) int
    t2_step: np.ndarray             # (N,) int
    paid_t1: np.ndarray             # (N, 2) [principal, interest]
    paid_t2: np.ndarray             # (N, 2)
    state_t1: np.ndarray            # (N,) int, sentinel -1 if unobserved
    state_t2: np.ndarray            # (N,) int, sentinel -1 if unobserved
    mask_paid_t1: np.ndarray        # (N,) {0,1}
    mask_paid_t2: np.ndarray        # (N,) {0,1}
    mask_state_t1: np.ndarray       # (N,) {0,1}
    mask_state_t2: np.ndarray       # (N,) {0,1}
    loan_ids: np.ndarray            # (N,) str

    def __len__(self):
        return len(self.features)


class TrajectoryBuilder:
    """Stateful feature pipeline: fit on train, transform any split."""

    def __init__(
        self,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    ):
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.medians_: dict[str, float] = {}
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []
        self._fitted = False

    @staticmethod
    def _coerce_numeric(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce")

    def fit(self, df: pd.DataFrame) -> "TrajectoryBuilder":
        for col in self.numeric_features:
            if col in df.columns:
                med = self._coerce_numeric(df[col]).median()
                self.medians_[col] = float(med) if pd.notna(med) else 0.0
            else:
                self.medians_[col] = 0.0
        for col in self.categorical_features:
            if col not in df.columns:
                self.categories_[col] = [UNKNOWN]
                continue
            vals = df[col].astype("object").where(df[col].notna(), UNKNOWN)
            uniq = sorted(vals.astype(str).unique().tolist())
            if UNKNOWN not in uniq:
                uniq = [UNKNOWN] + uniq
            self.categories_[col] = uniq
        # final feature-name order
        names = []
        for col in self.numeric_features:
            names.append(col)
            names.append(col + "__missing")
        for col in self.categorical_features:
            for cat in self.categories_[col]:
                names.append(f"{col}={cat}")
        self.feature_names_ = names
        self._fitted = True
        return self

    def _encode_numeric(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), 2 * len(self.numeric_features)), dtype=np.float32)
        for i, col in enumerate(self.numeric_features):
            if col in df.columns:
                vals = self._coerce_numeric(df[col]).to_numpy(dtype=np.float64)
                miss = np.isnan(vals)
                imputed = np.where(miss, self.medians_[col], vals).astype(np.float32)
                out[:, 2 * i] = imputed
                out[:, 2 * i + 1] = miss.astype(np.float32)
            else:
                out[:, 2 * i] = self.medians_[col]
                out[:, 2 * i + 1] = 1.0
        return out

    def _encode_categorical(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in self.categorical_features:
            cats = self.categories_[col]
            if col not in df.columns:
                blk = np.zeros((len(df), len(cats)), dtype=np.float32)
                blk[:, 0] = 1.0  # all -> UNKNOWN
            else:
                series = df[col].astype("object").where(df[col].notna(), UNKNOWN).astype(str)
                idx = series.map({c: i for i, c in enumerate(cats)})
                idx = idx.fillna(0).astype(int).to_numpy()  # unseen categories -> UNKNOWN
                blk = np.zeros((len(df), len(cats)), dtype=np.float32)
                blk[np.arange(len(df)), idx] = 1.0
            cols.append(blk)
        return np.concatenate(cols, axis=1) if cols else np.zeros((len(df), 0), np.float32)

    def transform(self, df: pd.DataFrame) -> TrajectoryArrays:
        if not self._fitted:
            raise RuntimeError("call .fit() before .transform()")

        num = self._encode_numeric(df)
        cat = self._encode_categorical(df)
        features = np.concatenate([num, cat], axis=1)

        # loan-term scalars used by the model (planned trajectory)
        n_payments = df["NrOfScheduledPayments"].fillna(df["LoanDuration"]).fillna(0).astype(int).to_numpy()
        monthly_payment = df["MonthlyPayment"].fillna(0.0).astype(np.float32).to_numpy()
        issued_amount = df["Amount"].fillna(0.0).astype(np.float32).to_numpy()

        # observation timing — snap real-valued months to nearest integer step
        t1_step = df["months_at_t1"].round().clip(lower=0).astype(int).to_numpy()
        t2_step = df["months_at_t2"].round().clip(lower=0).astype(int).to_numpy()

        # observed payments
        paid_t1 = np.stack([
            df["PrincipalPaymentsMade"].astype(np.float64).to_numpy(),
            df["InterestAndPenaltyPaymentsMade"].astype(np.float64).to_numpy(),
        ], axis=1).astype(np.float32)
        paid_t2 = np.stack([
            df["principal_paid_total"].astype(np.float64).to_numpy(),
            df["interest_paid_total"].astype(np.float64).to_numpy(),
        ], axis=1).astype(np.float32)

        mask_paid_t1 = (~np.isnan(paid_t1).any(axis=1)).astype(np.float32)
        mask_paid_t2 = (~np.isnan(paid_t2).any(axis=1)).astype(np.float32)
        paid_t1 = np.nan_to_num(paid_t1, nan=0.0)
        paid_t2 = np.nan_to_num(paid_t2, nan=0.0)

        # observed states (sentinel -1 if unobserved)
        state_t1_raw = df["state_at_t1"].to_numpy()
        state_t2_raw = df["state_at_t2"].to_numpy()
        mask_state_t1 = (~np.isnan(state_t1_raw)).astype(np.float32)
        mask_state_t2 = (~np.isnan(state_t2_raw)).astype(np.float32)
        state_t1 = np.where(np.isnan(state_t1_raw), -1, state_t1_raw).astype(np.int64)
        state_t2 = np.where(np.isnan(state_t2_raw), -1, state_t2_raw).astype(np.int64)

        return TrajectoryArrays(
            features=features,
            feature_names=list(self.feature_names_),
            n_payments=n_payments,
            monthly_payment=monthly_payment,
            issued_amount=issued_amount,
            t1_step=t1_step,
            t2_step=t2_step,
            paid_t1=paid_t1,
            paid_t2=paid_t2,
            state_t1=state_t1,
            state_t2=state_t2,
            mask_paid_t1=mask_paid_t1,
            mask_paid_t2=mask_paid_t2,
            mask_state_t1=mask_state_t1,
            mask_state_t2=mask_state_t2,
            loan_ids=df["LoanId"].astype(str).to_numpy(),
        )


def standardize_payments(arrays: TrajectoryArrays, scale: np.ndarray | None = None) -> tuple[TrajectoryArrays, np.ndarray]:
    """Divide payment targets by ``issued_amount`` so they live in roughly [0, 1+].

    Pass ``scale`` produced on the train split to apply the same scaling on
    val / test. Returns ``(scaled_arrays, scale)``.
    """
    if scale is None:
        # use per-loan issued_amount as the scale; protects against batch-wide drift
        scale = np.where(arrays.issued_amount > 0, arrays.issued_amount, 1.0).astype(np.float32)
    paid_t1 = arrays.paid_t1 / scale[:, None]
    paid_t2 = arrays.paid_t2 / scale[:, None]
    return (
        TrajectoryArrays(
            features=arrays.features,
            feature_names=list(arrays.feature_names),
            n_payments=arrays.n_payments,
            monthly_payment=arrays.monthly_payment / np.where(scale > 0, scale, 1.0),
            issued_amount=arrays.issued_amount,
            t1_step=arrays.t1_step,
            t2_step=arrays.t2_step,
            paid_t1=paid_t1.astype(np.float32),
            paid_t2=paid_t2.astype(np.float32),
            state_t1=arrays.state_t1,
            state_t2=arrays.state_t2,
            mask_paid_t1=arrays.mask_paid_t1,
            mask_paid_t2=arrays.mask_paid_t2,
            mask_state_t1=arrays.mask_state_t1,
            mask_state_t2=arrays.mask_state_t2,
            loan_ids=arrays.loan_ids,
        ),
        scale,
    )


def feature_means_stds(arrays: TrajectoryArrays) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and std for input standardization (compute on train)."""
    x = arrays.features
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return mean.astype(np.float32), std


if __name__ == "__main__":
    from bondora_loader import load_joined, get_splits, filter_min_observed
    from bondora_states import apply_states

    df = load_joined()
    df = apply_states(df)
    df = filter_min_observed(df, min_months_at_t1=6)
    train, val, test = get_splits(df)

    builder = TrajectoryBuilder().fit(train)
    a_train = builder.transform(train)
    a_val = builder.transform(val)
    a_test = builder.transform(test)

    print(f"feature_dim: {a_train.features.shape[1]}")
    print(f"train: {len(a_train):,}, val: {len(a_val):,}, test: {len(a_test):,}")
    print(f"t1_step  range: {a_train.t1_step.min()} .. {a_train.t1_step.max()} (median {np.median(a_train.t1_step):.0f})")
    print(f"t2_step  range: {a_train.t2_step.min()} .. {a_train.t2_step.max()} (median {np.median(a_train.t2_step):.0f})")
    print(f"n_payments range: {a_train.n_payments.min()} .. {a_train.n_payments.max()} (median {np.median(a_train.n_payments):.0f})")
    print(f"state_t1 mask: {a_train.mask_state_t1.mean()*100:.1f}% observed")
    print(f"state_t2 mask: {a_train.mask_state_t2.mean()*100:.1f}% observed")
    print(f"paid_t1 mask:  {a_train.mask_paid_t1.mean()*100:.1f}% observed")
    print(f"paid_t2 mask:  {a_train.mask_paid_t2.mean()*100:.1f}% observed")
