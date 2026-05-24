"""Loader for the joined Bondora 2021 + 2026 snapshots.

Two files in data/ (both gitignored):
    LoanData_Bondora.csv          academic snapshot, 2021-07-20, 112 columns
    loan_dataset_investor.xlsx    investor snapshot, 2026-03-31, 31 columns

Inner-joined on LoanId, ~179k loans × ~142 columns. Per loan we get rich
at-issuance features (demographics, income breakdown, employment), two
explicit observations of cumulative paid principal/interest, lifecycle event
timestamps (DefaultDate, LastPaymentOn, ...) and a deterministic planned
trajectory derived from MonthlyPayment x NrOfScheduledPayments.

Run this module directly to print sanity stats.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


DATA_DIR = Path("data")
ACADEMIC_PATH = DATA_DIR / "LoanData_Bondora.csv"
INVESTOR_PATH = DATA_DIR / "loan_dataset_investor.xlsx"
CACHE_PATH = DATA_DIR / "_bondora_joined.pkl"

T1 = pd.Timestamp("2021-07-20")  # academic snapshot date
T2 = pd.Timestamp("2026-03-31")  # investor snapshot date
RANDOM_STATE = 42

DATE_COLUMNS = (
    "LoanDate", "FirstPaymentDate", "MaturityDate_Original",
    "MaturityDate_Last", "DefaultDate", "LastPaymentOn",
    "DebtOccuredOn", "DebtOccuredOnForSecondary", "ReScheduledOn",
    "ContractEndDate", "StageActiveSince",
    "loan_issued_at", "early_repaid_at", "next_payment_date_local",
    "debt_occured_date_local", "loan_last_recorded_action_date_local",
)

# logical_name -> (column in 2021 academic, column in 2026 investor)
ALIGNED_COLUMNS = {
    "country":              ("Country",                          "country"),
    "issue_date":           ("LoanDate",                         "loan_issued_at"),
    "issued_amount":        ("Amount",                           "issued_amount"),
    "interest_rate":        ("Interest",                         "initial_interest_rate"),
    "loan_duration_months": ("LoanDuration",                     "initial_loan_duration"),
    "status":               ("Status",                           "loan_status"),
    "principal_paid":       ("PrincipalPaymentsMade",            "principal_paid_total"),
    "interest_paid":        ("InterestAndPenaltyPaymentsMade",   "interest_paid_total"),
    "principal_balance":    ("PrincipalBalance",                 "principal_balance"),
    "days_past_due":        ("CurrentDebtDaysPrimary",           "days_past_due_principal"),
}


def load_academic(path=ACADEMIC_PATH):
    """2021 academic snapshot. 179,235 loans x 112 columns."""
    df = pd.read_csv(path, low_memory=False)
    df["LoanId"] = df["LoanId"].astype(str).str.upper().str.strip()
    return df


def load_investor(path=INVESTOR_PATH):
    """2026 investor snapshot. 737,889 loans x 31 columns."""
    df = pd.read_excel(path, sheet_name="Loan Dataset")
    df["loan_id"] = df["loan_id"].astype(str).str.upper().str.strip()
    return df


def load_joined(
    academic_path=ACADEMIC_PATH,
    investor_path=INVESTOR_PATH,
    add_derived=True,
    use_cache=True,
    cache_path=CACHE_PATH,
):
    """Inner-join the two snapshots on LoanId. ~179k loans x ~142 columns.

    If ``use_cache`` and the pickle cache exists, read from it (raw join, no
    derived features). Otherwise, do the merge from source and write the cache.
    ``add_derived`` re-applies date parsing and derived flags on every call.
    """
    if use_cache and cache_path.exists():
        df = pd.read_pickle(cache_path)
    else:
        academic = load_academic(academic_path)
        investor = load_investor(investor_path)
        df = academic.merge(
            investor.rename(columns={"loan_id": "LoanId"}),
            on="LoanId",
            how="inner",
        )
        if use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_pickle(cache_path)
    if add_derived:
        df = add_derived_features(df)
    return df


def add_derived_features(df):
    """Parse dates, compute months_at_t1 / months_at_t2, harmonize default flags."""
    df = df.copy()
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if "LoanDate" in df.columns:
        df["months_at_t1"] = ((T1 - df["LoanDate"]).dt.days / 30.44).clip(lower=0)
        df["months_at_t2"] = ((T2 - df["LoanDate"]).dt.days / 30.44).clip(lower=0)
    if "DefaultDate" in df.columns:
        df["is_default_2021"] = df["DefaultDate"].notna() & (df["DefaultDate"] <= T1)
    if "is_default" in df.columns:
        df["is_default_2026"] = df["is_default"].fillna(0).astype(bool)
    return df


def aligned_columns_df():
    """The 2021 <-> 2026 column-pair mapping as a tidy DataFrame."""
    rows = [(k, v[0], v[1]) for k, v in ALIGNED_COLUMNS.items()]
    return pd.DataFrame(rows, columns=["attribute", "col_2021", "col_2026"])


def get_splits(
    df,
    test_size=0.2,
    val_size=0.2,
    stratify_by="is_default_2026",
    random_state=RANDOM_STATE,
):
    """Stratified 64/16/20 train/val/test split, matching utils.get_splits.

    Returns ``(train, val, test)`` as DataFrames preserving the input index.
    """
    strat = df[stratify_by] if stratify_by and stratify_by in df.columns else None
    train_temp_idx, test_idx = train_test_split(
        df.index, test_size=test_size, random_state=random_state, stratify=strat,
    )
    strat_temp = strat.loc[train_temp_idx] if strat is not None else None
    train_idx, val_idx = train_test_split(
        train_temp_idx, test_size=val_size, random_state=random_state, stratify=strat_temp,
    )
    return df.loc[train_idx].copy(), df.loc[val_idx].copy(), df.loc[test_idx].copy()


def filter_min_observed(df, min_months_at_t1=6):
    """Drop loans with too little observed life at t1 (typical N=6)."""
    if "months_at_t1" not in df.columns:
        raise ValueError("call add_derived_features first")
    return df.loc[df["months_at_t1"] >= min_months_at_t1].copy()


def get_splits_by_borrower(
    df,
    group_col="UserName",
    test_size=0.2,
    val_size=0.2,
    random_state=RANDOM_STATE,
):
    """Group-aware 64/16/20 train/val/test split. Every borrower (``group_col``)
    ends up in exactly one split — eliminates the cross-split leakage that
    `get_splits` allows.

    Stratification is **not** enforced; per-split default rates should be
    similar by law of large numbers given ~85k unique borrowers, but the
    caller should verify.

    Returns ``(train, val, test)`` as DataFrames preserving the input index.
    Borrowers with NaN ``group_col`` are kept as a single virtual group called
    ``"__unknown__"`` so they all land in one split rather than scattering.
    """
    if group_col not in df.columns:
        raise ValueError(f"missing group column {group_col!r}")
    groups = df[group_col].fillna("__unknown__").astype(str).to_numpy()
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    tv_idx, test_idx = next(gss_test.split(df, groups=groups))
    groups_tv = groups[tv_idx]
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_rel, val_rel = next(gss_val.split(np.arange(len(tv_idx)), groups=groups_tv))
    train_idx = tv_idx[train_rel]
    val_idx = tv_idx[val_rel]
    return (
        df.iloc[train_idx].copy(),
        df.iloc[val_idx].copy(),
        df.iloc[test_idx].copy(),
    )


if __name__ == "__main__":
    df = load_joined()
    print(f"joined: {df.shape[0]:,} loans x {df.shape[1]} columns")
    print(f"is_default_2021: {df['is_default_2021'].sum():,} ({df['is_default_2021'].mean()*100:.1f}%)")
    print(f"is_default_2026: {df['is_default_2026'].sum():,} ({df['is_default_2026'].mean()*100:.1f}%)")
    print(f"months_at_t1: median={df['months_at_t1'].median():.1f}, max={df['months_at_t1'].max():.1f}")
    print(f"months_at_t2: median={df['months_at_t2'].median():.1f}, max={df['months_at_t2'].max():.1f}")

    df_filt = filter_min_observed(df, min_months_at_t1=6)
    print(f"\nafter filter_min_observed(>=6 months at t1): {df_filt.shape[0]:,} loans")

    train, val, test = get_splits(df_filt)
    print(f"splits: train={len(train):,}, val={len(val):,}, test={len(test):,}")
    print(
        f"default rate per split (2026): "
        f"train={train['is_default_2026'].mean():.3f}, "
        f"val={val['is_default_2026'].mean():.3f}, "
        f"test={test['is_default_2026'].mean():.3f}"
    )
    print(f"\nALIGNED_COLUMNS:")
    print(aligned_columns_df().to_string(index=False))
