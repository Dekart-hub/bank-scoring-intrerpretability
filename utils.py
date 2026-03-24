import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)


DATA_PATH = "data/UCI_Credit_Card.csv"
RANDOM_STATE = 42


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    X = df.drop(columns=["default.payment.next.month"])
    y = df["default.payment.next.month"]
    return X, y


def get_splits(X, y, test_size=0.2, val_size=0.2, random_state=RANDOM_STATE):
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train, X_val=None, X_test=None):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    result = [X_train_s, scaler]
    if X_val is not None:
        result.insert(1, scaler.transform(X_val))
    if X_test is not None:
        result.insert(-1, scaler.transform(X_test))
    return tuple(result)


def evaluate_model(y_true, y_proba, name="Model", threshold=0.5, print_report=True):
    auc = roc_auc_score(y_true, y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    results = {"model": name, "auc": auc, "precision": prec, "recall": rec, "f1": f1}

    if print_report:
        print(f"\n{'='*40}")
        print(f"  {name}")
        print(f"{'='*40}")
        print(f"  ROC-AUC:    {auc:.4f}")
        print(f"  Precision:  {prec:.4f}")
        print(f"  Recall:     {rec:.4f}")
        print(f"  F1-score:   {f1:.4f}")

    return results


def plot_learning_curves(estimator, X, y, train_sizes=None, cv=5, scoring="roc_auc",
                         title="Learning Curve", ax=None):
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        estimator, X, y, train_sizes=train_sizes, cv=cv,
        scoring=scoring, n_jobs=-1, random_state=RANDOM_STATE
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1, color="tab:blue")
    ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.1, color="tab:orange")
    ax.plot(train_sizes_abs, train_mean, "o-", color="tab:blue", label="Train")
    ax.plot(train_sizes_abs, val_mean, "o-", color="tab:orange", label="Validation")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel(scoring.upper().replace("_", "-"))
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    return ax


def random_label_experiment(model_factory, X, y, n_trials=5, test_size=0.2,
                            random_state=RANDOM_STATE):
    real_aucs = []
    shuffled_aucs = []

    for i in range(n_trials):
        rs = random_state + i
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=rs, stratify=y
        )

        # real labels
        model = model_factory()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        real_aucs.append(roc_auc_score(y_test, proba))

        # shuffled labels
        y_shuffled = y_train.copy()
        rng = np.random.RandomState(rs)
        y_shuffled = pd.Series(rng.permutation(y_shuffled.values), index=y_shuffled.index)

        model_shuf = model_factory()
        model_shuf.fit(X_train, y_shuffled)
        proba_shuf = model_shuf.predict_proba(X_test)[:, 1]
        shuffled_aucs.append(roc_auc_score(y_test, proba_shuf))

    return {
        "real_auc_mean": np.mean(real_aucs),
        "real_auc_std": np.std(real_aucs),
        "shuffled_auc_mean": np.mean(shuffled_aucs),
        "shuffled_auc_std": np.std(shuffled_aucs),
        "real_aucs": real_aucs,
        "shuffled_aucs": shuffled_aucs,
    }


def plot_random_label_results(results_dict, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    names = list(results_dict.keys())
    real_means = [r["real_auc_mean"] for r in results_dict.values()]
    real_stds = [r["real_auc_std"] for r in results_dict.values()]
    shuf_means = [r["shuffled_auc_mean"] for r in results_dict.values()]
    shuf_stds = [r["shuffled_auc_std"] for r in results_dict.values()]

    x = np.arange(len(names))
    width = 0.35

    ax.bar(x - width/2, real_means, width, yerr=real_stds, label="Real Labels", color="tab:blue", alpha=0.8)
    ax.bar(x + width/2, shuf_means, width, yerr=shuf_stds, label="Shuffled Labels", color="tab:red", alpha=0.8)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Random (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Random Labels Fit Experiment")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    return ax
