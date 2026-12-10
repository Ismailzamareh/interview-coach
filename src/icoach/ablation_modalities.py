"""Post-hoc ablation (after the single test run): what does each group of modalities add?
Same recipe as notebook 07: alpha on val, refit on train+val, person-grouped OOF stacking."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from icoach import fusion as FU
ROOT = Path(__file__).resolve().parents[2]
D, X, meta = FU.load_all(ROOT)
y = meta["interview"].values.astype("float32"); groups = meta["youtube_id"].values
X["vision_all"] = np.hstack([X["face"], X["scene"]])
X["audio_all"] = np.hstack([X["wavlm"], X["egemaps"]])
SETS = {
 "face only": ["face"],
 "vision stack (face+scene)": ["face", "scene", "vision_all"],
 "audio stack (wavlm+egemaps)": ["wavlm", "egemaps", "audio_all"],
 "vision+audio stack (no text)": ["face", "scene", "wavlm", "egemaps", "all_nt"],
 "full stack (final)": ["face", "scene", "wavlm", "egemaps", "text", "all"],
}
X["all_nt"] = np.hstack([X[k] for k in ["face", "scene", "wavlm", "egemaps"]])
rows, PRED = [], {}
for pn, p in FU.protocols(meta).items():
    tv, te = p["train"] | p["val"], p["test"]
    al = {n: FU.choose_alpha(X[n], y, p["train"], p["val"])[0] for n in set(sum(SETS.values(), []))}
    PRED[pn] = {}
    for name, ins in SETS.items():
        if len(ins) == 1:
            pr = FU.ridge(al[ins[0]]).fit(X[ins[0]][tv], y[tv]).predict(X[ins[0]][te]); w = None
        else:
            pr, w = FU.stacking({n: X[n] for n in ins}, y, groups, tv, te, al)
        PRED[pn][name] = pr
        lo, hi = FU.bootstrap_ci(y[te], pr)
        rows.append(dict(protocol=pn, model=name, test_acc=FU.acc(y[te], pr), ci_low=lo, ci_high=hi,
                         weights=None if w is None else w.round(3).to_dict()))
    full = PRED[pn]["full stack (final)"]
    for ref in ["face only", "vision stack (face+scene)", "vision+audio stack (no text)"]:
        g, (lo, hi) = FU.paired_bootstrap(y[te], full, PRED[pn][ref])
        rows.append(dict(protocol=pn, model=f"gain full vs {ref}", test_acc=g, ci_low=lo, ci_high=hi))
    g, (lo, hi) = FU.paired_bootstrap(y[te], PRED[pn]["vision+audio stack (no text)"], PRED[pn]["vision stack (face+scene)"])
    rows.append(dict(protocol=pn, model="gain adding audio to vision", test_acc=g, ci_low=lo, ci_high=hi))
out = pd.DataFrame(rows); out.to_csv(ROOT / "results" / "09_modality_ablation.csv", index=False)
pd.set_option("display.width", 200); print(out.round(4).to_string())
