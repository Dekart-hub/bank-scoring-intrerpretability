"""Baselines for the velocity-direction validation phase.

Three baselines on the same at-issuance feature block (161-dim plus the
``Country`` one-hot) used by Style A and Style B:

    majority_class:  always predict the most frequent train class
    logreg:          L2-regularized multinomial / binary logistic regression
    lightgbm:        gradient-boosted decision trees

Each baseline returns predicted probabilities and labels on the test set
plus a metric dict (accuracy, macro recall, per-class recall, binary AUC,
binary AP). Used to put Style A / Style B in honest context — the
canonical "is the latent dynamics adding anything?" check.

Run this module directly to reproduce baseline numbers on the borrower-split
+ state-fixed cohort.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    recall_score, roc_auc_score,
)


@dataclass
class BaselineResult:
    name: str
    proba_test: np.ndarray         # (N, K) for multi-class; (N,) for binary
    pred_test: np.ndarray          # (N,) int
    metrics: dict
    feature_importance: np.ndarray | None = None


def _metrics_3class(y_true, proba, pred, n_classes=3):
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_recall": float(recall_score(y_true, pred, average="macro", zero_division=0)),
        "per_class_recall": [
            float(recall_score(y_true, pred, labels=[c], average="macro", zero_division=0))
            for c in range(n_classes)
        ],
        "report": classification_report(y_true, pred, output_dict=True, zero_division=0),
    }


def _metrics_binary(y_true, proba_pos, pred):
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba_pos)) if len(np.unique(y_true)) > 1 else float("nan"),
        "avg_precision": float(average_precision_score(y_true, proba_pos)) if len(np.unique(y_true)) > 1 else float("nan"),
        "recall_pos": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
        "recall_neg": float(recall_score(y_true, pred, pos_label=0, zero_division=0)),
    }


def majority_class(y_train, y_test, n_classes=3, binary=False):
    counts = np.bincount(y_train, minlength=n_classes if not binary else 2)
    majority = int(np.argmax(counts))
    pred = np.full(len(y_test), majority, dtype=np.int64)
    if binary:
        proba = np.full(len(y_test), counts[1] / counts.sum(), dtype=np.float64)
        metrics = _metrics_binary(y_test, proba, pred)
    else:
        proba = np.tile((counts / counts.sum()).astype(np.float64), (len(y_test), 1))
        metrics = _metrics_3class(y_test, proba, pred, n_classes=n_classes)
    return BaselineResult("majority_class", proba, pred, metrics)


def logreg(X_train, y_train, X_test, y_test, n_classes=3, binary=False,
           C=1.0, max_iter=1000, random_state=42):
    # sklearn >= 1.5 infers multinomial automatically when y is multi-class
    model = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    if binary:
        proba = model.predict_proba(X_test)[:, 1]
        metrics = _metrics_binary(y_test, proba, pred)
    else:
        proba = model.predict_proba(X_test)
        metrics = _metrics_3class(y_test, proba, pred, n_classes=n_classes)
    importance = np.abs(model.coef_).mean(axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_[0])
    return BaselineResult("logreg", proba, pred, metrics, feature_importance=importance)


def lightgbm_baseline(
    X_train, y_train, X_val, y_val, X_test, y_test,
    n_classes=3, binary=False,
    num_leaves=63, learning_rate=0.05, n_estimators=500,
    early_stopping_rounds=20, random_state=42,
):
    import lightgbm as lgb
    if binary:
        params = dict(
            objective="binary", metric="binary_logloss",
            num_leaves=num_leaves, learning_rate=learning_rate,
            n_estimators=n_estimators, random_state=random_state, verbose=-1,
        )
    else:
        params = dict(
            objective="multiclass", num_class=n_classes, metric="multi_logloss",
            num_leaves=num_leaves, learning_rate=learning_rate,
            n_estimators=n_estimators, random_state=random_state, verbose=-1,
        )
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    if binary:
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(np.int64)
        metrics = _metrics_binary(y_test, proba, pred)
    else:
        proba = model.predict_proba(X_test)
        pred = proba.argmax(axis=1)
        metrics = _metrics_3class(y_test, proba, pred, n_classes=n_classes)
    importance = model.booster_.feature_importance(importance_type="gain")
    return BaselineResult("lightgbm", proba, pred, metrics, feature_importance=importance)


if __name__ == "__main__":
    from bondora_loader import load_joined, filter_min_observed, get_splits_by_borrower
    from bondora_states import apply_states, UnifiedState
    from bondora_trajectories import TrajectoryBuilder, feature_means_stds

    REMAP_4_TO_3 = np.array([0, 0, 1, 2], dtype=np.int64)
    STATE_NAMES_3C = {0: "ACTIVE", 1: "DEFAULTED", 2: "REPAID"}

    df = load_joined()
    df = apply_states(df)
    df = filter_min_observed(df, min_months_at_t1=6)
    train_df, val_df, test_df = get_splits_by_borrower(df, group_col="UserName")

    builder = TrajectoryBuilder().fit(train_df)
    a_train = builder.transform(train_df)
    a_val = builder.transform(val_df)
    a_test = builder.transform(test_df)

    # 3-class remap
    for A in (a_train, a_val, a_test):
        mask = A.state_t2 >= 0
        A.state_t2[mask] = REMAP_4_TO_3[A.state_t2[mask]]

    feat_mean, feat_std = feature_means_stds(a_train)
    X_train = (a_train.features - feat_mean) / feat_std
    X_val = (a_val.features - feat_mean) / feat_std
    X_test = (a_test.features - feat_mean) / feat_std
    y_train = a_train.state_t2.astype(np.int64)
    y_val = a_val.state_t2.astype(np.int64)
    y_test = a_test.state_t2.astype(np.int64)

    print(f"shape: X_train {X_train.shape}, X_test {X_test.shape}")
    print(f"3-class train counts: {dict(zip(STATE_NAMES_3C.values(), np.bincount(y_train).tolist()))}")

    for fn_args in [
        (majority_class, (y_train, y_test), {"n_classes": 3}),
        (logreg, (X_train, y_train, X_test, y_test), {"n_classes": 3}),
        (lightgbm_baseline, (X_train, y_train, X_val, y_val, X_test, y_test), {"n_classes": 3}),
    ]:
        fn, args, kw = fn_args
        result = fn(*args, **kw)
        m = result.metrics
        rec = m["per_class_recall"]
        print(f"\n{result.name:18s} acc {m['accuracy']:.4f}  macro_rec {m['macro_recall']:.4f}  per-class [{rec[0]:.2f} {rec[1]:.2f} {rec[2]:.2f}]")
