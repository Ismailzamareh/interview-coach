"""Step 7: one model per kind of information, then join them (fusion and stacking).

Used by notebook 07. Everything here is light (Ridge / linear models on saved features),
so it runs in a minute on a laptop CPU.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = (1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000)
MODALITIES = ["face", "scene", "wavlm", "egemaps", "text"]
WINNER_TEST = 0.9209          # Kaya et al. 2017, ChaLearn CVPR'17 job-candidate screening, official test
BASELINE_TEST = 0.9162        # challenge organisers' baseline


def load_all(root):
    """All step-6 features in one place: a dict of arrays (one row per clip) and a table of labels/splits."""
    root = Path(root)
    mm = root / "data" / "multimodal"
    parts = [dict(np.load(p, allow_pickle=True)) for p in sorted(mm.glob("v2_shard_*.npz"))]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t = np.load(mm / "text_mpnet.npz", allow_pickle=True)
    pos = {c: i for i, c in enumerate(t["clip"])}
    D["text_emb"] = t["text"][[pos[c] for c in D["clip"]]]
    lab = pd.read_csv(root / "data" / "labels.csv").set_index("clip").loc[D["clip"]]
    split = pd.read_csv(root / "data" / "split.csv").set_index("clip").loc[D["clip"]]
    meta = lab.reset_index()
    meta["our_split"] = split["our_split"].values
    X = {"face": D["face_clip"], "scene": D["scene_clip"], "wavlm": D["wavlm"],
         "egemaps": D["egemaps"], "text": D["text_emb"]}
    X["all"] = np.hstack([X[k] for k in MODALITIES])
    return D, X, meta


def protocols(meta):
    """A = the official challenge split (same as the winner). B = our split by person (no leakage)."""
    A = {s: (meta["split"] == s).values for s in ["train", "val", "test"]}
    B = {s: (meta["our_split"] == s).values for s in ["train", "val", "test"]}
    return {"A_official": A, "B_person": B}


def acc(y, p):
    """The challenge score: 1 - mean absolute error (higher is better)."""
    return 1 - np.abs(np.clip(p, 0, 1) - y).mean()


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def choose_alpha(X, y, tr, va, alphas=ALPHAS):
    """Try each alpha on the training part, keep the one with the best validation score."""
    scores = {a: acc(y[va], ridge(a).fit(X[tr], y[tr]).predict(X[va])) for a in alphas}
    best = max(scores, key=scores.get)
    return best, scores[best]


def out_of_fold(X, y, groups, tr, alpha, k=5):
    """Predictions for the training rows from models that never saw them (folds by person)."""
    idx = np.where(tr)[0]
    oof = np.zeros(len(idx))
    for a, b in GroupKFold(k).split(idx, groups=groups[idx]):
        oof[b] = ridge(alpha).fit(X[idx[a]], y[idx[a]]).predict(X[idx[b]])
    return oof


def stacking(Xs, y, groups, tr, ev, alphas):
    """One Ridge per kind of information -> a small linear model (weights >= 0) learns how to join them."""
    names = list(Xs)
    oof = np.column_stack([out_of_fold(Xs[n], y, groups, tr, alphas[n]) for n in names])
    ev_pred = np.column_stack([ridge(alphas[n]).fit(Xs[n][tr], y[tr]).predict(Xs[n][ev]) for n in names])
    meta_model = LinearRegression(positive=True).fit(oof, y[tr])
    weights = pd.Series(meta_model.coef_, index=names)
    return meta_model.predict(ev_pred), weights


def bootstrap_ci(y, p, n=2000, seed=0):
    """95% interval of the score: resample the test clips 2000 times."""
    rng = np.random.default_rng(seed)
    e = np.abs(np.clip(p, 0, 1) - y)
    s = [1 - e[rng.integers(0, len(e), len(e))].mean() for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])


def paired_bootstrap(y, p1, p2, n=2000, seed=0):
    """Is model 1 better than model 2 on the same clips? Mean gain and 95% interval."""
    rng = np.random.default_rng(seed)
    d = np.abs(np.clip(p2, 0, 1) - y) - np.abs(np.clip(p1, 0, 1) - y)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(s, [2.5, 97.5])
