"""Classical ensemble members + stacking (v4).

Members: calibrated LinearSVM (C tuned on validation), ComplementNB,
LogisticRegression — all on the fuzzy-selected TF-IDF features. The final
blend is a logistic-regression stacker chosen by cross-validation *on the
validation split only* (train.py); the test set is never used for tuning.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC


def train_classical(X_train, y_train, X_val=None, y_val=None) -> dict:
    """Returns {'svm': ..., 'nb': ..., 'lr': ...}. SVM C is picked by
    validation macro-F1 when a validation set is supplied (v3 fixed C=1.0)."""
    best_c = 1.0
    if X_val is not None and y_val is not None:
        best = -1.0
        for C in (0.1, 0.3, 1.0, 3.0):
            m = LinearSVC(C=C, max_iter=3000, class_weight="balanced")
            m.fit(X_train, y_train)
            f1 = f1_score(y_val, m.predict(X_val), average="macro", zero_division=0)
            if f1 > best:
                best, best_c = f1, C
        print(f"  LinearSVM C tuned on validation: C={best_c} (val F1-macro {best:.4f})")
    svm = CalibratedClassifierCV(LinearSVC(C=best_c, max_iter=3000, class_weight="balanced"), cv=3)
    svm.fit(X_train, y_train)
    nb = ComplementNB(alpha=0.1); nb.fit(X_train, y_train)
    lr = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", solver="lbfgs")
    lr.fit(X_train, y_train)
    return {"svm": svm, "nb": nb, "lr": lr}


def positive_proba(model, X) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    return proba[:, classes.index(1)] if 1 in classes else proba[:, -1]


# ---- stacking ---------------------------------------------------------------
def _matrix(probs: dict, members: list[str]) -> np.ndarray:
    return np.column_stack([probs[m] for m in members])


def fit_stacker(probs: dict, y, members: list[str] | None = None):
    members = members or list(probs.keys())
    meta = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
    meta.fit(_matrix(probs, members), y)
    return {"type": "stacker", "model": meta, "members": list(members)}


def stack_predict(ensemble: dict, probs: dict) -> np.ndarray:
    members = ensemble["members"]
    meta = ensemble["model"]
    X = _matrix(probs, members)
    classes = list(meta.classes_)
    p = meta.predict_proba(X)
    return p[:, classes.index(1)] if 1 in classes else p[:, -1]


def choose_ensemble(probs_val: dict, y_val) -> tuple[dict, np.ndarray]:
    """Pick stacker vs best-single vs equal-average by 5-fold CV *inside the
    validation split*, then refit on all of validation. Returns
    (ensemble_spec, validation_proba). The test set is untouched."""
    from sklearn.model_selection import StratifiedKFold
    members = list(probs_val.keys())
    y = np.asarray(y_val)
    n = len(y)
    strategies = ["stacker", "best_single", "average"] if len(members) >= 2 else ["best_single"]
    oof = {s: np.zeros(n) for s in strategies}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(np.zeros(n), y):
        tr_p = {m: probs_val[m][tr_idx] for m in members}
        va_p = {m: probs_val[m][va_idx] for m in members}
        if "stacker" in strategies:
            spec = fit_stacker(tr_p, y[tr_idx], members)
            oof["stacker"][va_idx] = stack_predict(spec, va_p)
        # best single chosen on the training folds only
        best_m, best_f1 = members[0], -1.0
        for m in members:
            f1 = f1_score(y[tr_idx], (tr_p[m] >= 0.5).astype(int), average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_m = f1, m
        oof["best_single"][va_idx] = va_p[best_m]
        if "average" in strategies:
            oof["average"][va_idx] = np.mean([va_p[m] for m in members], axis=0)
    scores = {s: f1_score(y, (oof[s] >= 0.5).astype(int), average="macro", zero_division=0)
              for s in strategies}
    chosen = max(scores, key=scores.get)
    print(f"  ensemble selection (5-fold CV on validation): "
          + ", ".join(f"{k} F1={v:.4f}" for k, v in scores.items()) + f" -> {chosen}")
    if chosen == "stacker":
        spec = fit_stacker(probs_val, y, members)
        return spec, stack_predict(spec, probs_val)
    if chosen == "best_single":
        # one-hot weights over the globally best member on full validation
        best_m = max(members, key=lambda m: f1_score(
            y, (probs_val[m] >= 0.5).astype(int), average="macro", zero_division=0))
        weights = {m: (1.0 if m == best_m else 0.0) for m in members}
        return {"type": "weights", "weights": weights, "members": members}, probs_val[best_m].copy()
    weights = {m: 1.0 / len(members) for m in members}
    return ({"type": "weights", "weights": weights, "members": members},
            np.mean([probs_val[m] for m in members], axis=0))
