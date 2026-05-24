"""Unified state space for the velocity direction.

Bondora's two snapshots use different status vocabularies (2021: Current /
Late / Repaid; 2026: Active / Repaid / Defaulted / Returned /
InPostFundingReview). This module maps both into a single 4-state space:

    CURRENT     loan is on schedule (no arrears, not defaulted)
    LATE        loan has arrears but has not formally defaulted
    DEFAULTED   loan has been flagged defaulted (treated as absorbing in
                model code — see note below)
    REPAID      loan has been fully repaid (absorbing)

Rows with ``loan_status in {Returned, InPostFundingReview}`` at t2 do not fit
this space and get NaN — caller decides whether to drop them.

NOTE: Empirically, ~62.5% of loans DEFAULTED at t1 show as REPAID at t2 — most
likely Bondora's accounting marks the debt 'repaid' once it is sold to a
recovery agency. For v0 we treat DEFAULTED as model-absorbing anyway (a model
simplification, not a data fact). A future extension could split out a
RECOVERED / sold-off state.

Design notes in ``bondora_state_definition.ipynb``.
"""

from enum import IntEnum

import numpy as np
import pandas as pd


class UnifiedState(IntEnum):
    CURRENT = 0
    LATE = 1
    DEFAULTED = 2
    REPAID = 3


ABSORBING_STATES = {UnifiedState.DEFAULTED, UnifiedState.REPAID}
STATE_NAMES = {int(s): s.name for s in UnifiedState}

T1 = pd.Timestamp("2021-07-20")
T2 = pd.Timestamp("2026-03-31")


def apply_states(df):
    """Add ``state_at_t1`` and ``state_at_t2`` columns to a joined frame.

    Required columns (from ``bondora_loader.load_joined``):
        Status, DefaultDate, loan_status, is_default, days_past_due_principal

    **Precedence rule (revised after validation V1.3):** the loan's *current*
    Status / loan_status at the snapshot date wins over historical
    DefaultDate. A loan with ``DefaultDate <= T1`` whose ``Status == 'Repaid'``
    at the 2021 snapshot is REPAID, not DEFAULTED: a defaulted loan that has
    since been repaid is, today, repaid. Symmetrically at t2.

    Empirically this affects ~6% of the cohort at t1 (10,743 / 179,235 loans),
    or 15% of all loans we'd otherwise label DEFAULTED at t1. See
    `validation_data.ipynb` §V1.3.
    """
    required = {"Status", "DefaultDate", "loan_status", "is_default",
                "days_past_due_principal"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    out = df.copy()

    # state at t1 — current Status takes precedence over historical default
    s1 = pd.Series(np.nan, index=df.index, dtype="float64")
    is_repaid_t1 = df["Status"] == "Repaid"
    defaulted_t1 = df["DefaultDate"].notna() & (df["DefaultDate"] <= T1)
    s1[is_repaid_t1] = int(UnifiedState.REPAID)
    s1[~is_repaid_t1 & defaulted_t1] = int(UnifiedState.DEFAULTED)
    s1[~is_repaid_t1 & ~defaulted_t1 & (df["Status"] == "Late")] = int(UnifiedState.LATE)
    s1[~is_repaid_t1 & ~defaulted_t1 & (df["Status"] == "Current")] = int(UnifiedState.CURRENT)
    out["state_at_t1"] = s1

    # state at t2 — current loan_status takes precedence over is_default flag
    s2 = pd.Series(np.nan, index=df.index, dtype="float64")
    is_repaid_t2 = df["loan_status"] == "Repaid"
    defaulted_t2 = (df["loan_status"] == "Defaulted") | (df["is_default"] == 1)
    s2[is_repaid_t2] = int(UnifiedState.REPAID)
    s2[~is_repaid_t2 & defaulted_t2] = int(UnifiedState.DEFAULTED)
    active = ~is_repaid_t2 & ~defaulted_t2 & (df["loan_status"] == "Active")
    dpd = df["days_past_due_principal"]
    is_late = dpd.notna() & (dpd > 0)
    s2[active & is_late] = int(UnifiedState.LATE)
    s2[active & ~is_late] = int(UnifiedState.CURRENT)
    out["state_at_t2"] = s2

    return out


def transition_table(df, dropna=True):
    """Cross-tab of state_at_t1 vs state_at_t2 with margins, labels as state names."""
    t1 = df["state_at_t1"].map(STATE_NAMES)
    t2 = df["state_at_t2"].map(STATE_NAMES)
    return pd.crosstab(t1, t2, margins=True, margins_name="all", dropna=dropna)


def censoring_mask(df, event="defaulted"):
    """Boolean mask of right-censored loans for a given absorbing event.

    A loan is censored if it has not entered the target absorbing state by t2.
    """
    if event == "defaulted":
        target = int(UnifiedState.DEFAULTED)
    elif event == "repaid":
        target = int(UnifiedState.REPAID)
    else:
        raise ValueError("event must be 'defaulted' or 'repaid'")
    return df["state_at_t2"] != target
