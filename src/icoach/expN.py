"""Experiment N (pre-registered 15 Dec 2026): can we beat Gan et al. 2023 with a significant margin?

A stack is a list of base learners. Each base learner = (name, feature set, target, model kind).
Every base learner is trained on the training rows; a non-negative linear model then combines
their out-of-fold predictions (5 folds grouped by person) into the interview score.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from . import fusion as FU

TRAITS = ["extraversion", "agreeableness", "conscientiousness", "neuroticism", "openness"]
GBM = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=0)


def gan_features(root, clips):
    """1,608 adjective similarities per clip (Gan et al.), from the gan_shard files made on the Mac."""
    mm = Path(root) / "data" / "multimodal"
    shards = sorted(mm.glob("gan_shard_*.npz"))
    if not shards:
        return None
    parts = [dict(np.load(p, allow_pickle=True)) for p in shards]
    clip = np.concatenate([p["clip"] for p in parts]); img = np.concatenate([p["img336"] for p in parts])
    pos = {c: i for i, c in enumerate(clip)}
    if not all(c in pos for c in clips):
        return None                                       # extraction not finished yet
    text = np.load(mm / "gan_text.npz", allow_pickle=True)["text"]
    return img[[pos[c] for c in clips]] @ text.T          # (clips, 1608)


def make_model(kind, alpha=None):
    return FU.ridge(alpha) if kind == "ridge" else HistGradientBoostingRegressor(**GBM)


_CACHE = {}   # the same base learner on the same rows is trained only once


def base_predictions(X, Y, groups, tr, ev, learners, alphas, k=5):
    """Out-of-fold predictions on the training rows and predictions on the evaluation rows."""
    idx = np.where(tr)[0]
    oof = np.zeros((len(idx), len(learners))); evp = np.zeros((ev.sum(), len(learners)))
    folds = list(GroupKFold(k).split(idx, groups=groups[idx]))
    for j, (name, feat, target, kind) in enumerate(learners):
        a = alphas.get((feat, target))
        key = (feat, target, kind, a, hash(tr.tobytes()), hash(ev.tobytes()))
        if key not in _CACHE:
            A, y = X[feat], Y[target]
            o = np.zeros(len(idx))
            for f_tr, f_va in folds:
                o[f_va] = make_model(kind, a).fit(A[idx[f_tr]], y[idx[f_tr]]).predict(A[idx[f_va]])
            _CACHE[key] = (o, make_model(kind, a).fit(A[tr], y[tr]).predict(A[ev]))
        oof[:, j], evp[:, j] = _CACHE[key]
    return oof, evp


def stack(oof, evp, y_tr, names):
    meta = LinearRegression(positive=True).fit(oof, y_tr)
    return meta.predict(evp), pd.Series(meta.coef_, index=names)


def choose_alphas(X, Y, tr, va, learners):
    out = {}
    for _, feat, target, kind in learners:
        if kind == "ridge" and (feat, target) not in out:
            out[(feat, target)] = FU.choose_alpha(X[feat], Y[target], tr, va)[0]
    return out


def p_paired(y, p_new, p_ref, n=20000, seed=0):
    """One-sided: share of paired resamples in which the new model is not better."""
    d = np.abs(np.clip(p_ref, 0, 1) - y) - np.abs(np.clip(p_new, 0, 1) - y)
    r = np.random.default_rng(seed)
    m = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), np.percentile(m, [2.5, 97.5]), (m <= 0).mean()


def p_fixed(y, p, ref, n=20000, seed=1):
    """One-sided: share of resamples in which our score is at or below a published score."""
    e = np.abs(np.clip(p, 0, 1) - y); r = np.random.default_rng(seed)
    s = np.array([1 - e[r.integers(0, len(e), len(e))].mean() for _ in range(n)])
    return (s <= ref).mean()
