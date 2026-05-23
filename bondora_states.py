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

    Default at t1 takes precedence — a loan with ``DefaultDate <= T1`` is
    DEFAULTED regardless of its 2021 Status. At t2 the active-loans branch
    splits CURRENT vs. LATE on ``days_past_due_principal``.
    """
    required = {"Status", "DefaultDate", "loan_status", "is_default",
                "days_past_due_principal"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    out = df.copy()

    # state at t1
    s1 = pd.Series(np.nan, index=df.index, dtype="float64")
    defaulted_t1 = df["DefaultDate"].notna() & (df["DefaultDate"] <= T1)
    s1[defaulted_t1] = int(UnifiedState.DEFAULTED)
    s1[~defaulted_t1 & (df["Status"] == "Repaid")] = int(UnifiedState.REPAID)
    s1[~defaulted_t1 & (df["Status"] == "Late")] = int(UnifiedState.LATE)
    s1[~defaulted_t1 & (df["Status"] == "Current")] = int(UnifiedState.CURRENT)
    out["state_at_t1"] = s1

    # state at t2
    s2 = pd.Series(np.nan, index=df.index, dtype="float64")
    s2[df["loan_status"] == "Repaid"] = int(UnifiedState.REPAID)
    defaulted_t2 = (df["loan_status"] == "Defaulted") | (df["is_default"] == 1)
    s2[defaulted_t2] = int(UnifiedState.DEFAULTED)
    active = (df["loan_status"] == "Active") & ~defaulted_t2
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
