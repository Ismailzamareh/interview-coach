"""Check that the live demo computes the same thing as the research pipeline.

Takes N official-test videos, runs them through the demo's own path (MediaPipe crop in this
process, CLIP + WavLM + openSMILE + numpy models in the scorer), and compares with:
  1. the features saved in step 6 for the same clips (cosine similarity, should be ~1)
  2. the real interview labels (the demo score should follow them)

    python -m app.check_demo --n 40
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    from app.scorer import Models, _load_encoders, SAMPLE_RATE
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    from src.icoach import multimodal as M, faces as F, download as Dl
    from src.icoach import config as C
    enc = _load_encoders(M.pick_device())
    models = Models(ROOT / "models" / "demo_models.npz")

    lab = pd.read_csv(ROOT / "data" / "labels.csv")
    test = lab[lab["split"] == "test"].sample(args.n, random_state=0)
    vids = Dl.find_videos(C.WORK / "fi").set_index("clip")
    parts = [dict(np.load(p, allow_pickle=True)) for p in sorted((ROOT / "data" / "multimodal").glob("v2_shard_*.npz"))]
    saved = {k: np.concatenate([p[k] for p in parts]) for k in ["clip", "face_clip", "scene_clip", "wavlm"]}
    pos = {c: i for i, c in enumerate(saved["clip"])}

    rows = []
    for k, (_, r) in enumerate(test.iterrows()):
        item = M.cpu_work((r["clip"], str(vids.loc[r["clip"], "path"])))   # same CPU work as step 6
        face = enc.images(item["faces"]).mean(0)
        scene = enc.images(item["scene"]).mean(0)
        voice = enc.voices([item["audio"]])[0][0]
        eg = np.where(np.isnan(item["egemaps"]), models.z["egemaps_fill"], item["egemaps"])
        pred = models.predict({"face": face, "scene": scene, "voice": voice, "prosody": eg})
        i = pos[r["clip"]]
        cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        rows.append({"clip": r["clip"], "label": r["interview"], "demo_score": pred["interview"]["score"],
                     "cos_face": cos(face, saved["face_clip"][i]), "cos_scene": cos(scene, saved["scene_clip"][i]),
                     "cos_voice": cos(voice, saved["wavlm"][i])})
        print(f"{k + 1}/{args.n}", rows[-1]["clip"], f"label {r['interview']:.2f}  demo {rows[-1]['demo_score']:.2f}",
              flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "demo_check.csv"
    df.to_csv(out, index=False)
    print("\nSame features as step 6? mean cosine  face %.3f  scene %.3f  voice %.3f"
          % (df.cos_face.mean(), df.cos_scene.mean(), df.cos_voice.mean()))
    print("Demo vs real labels:  1-MAE %.4f   Pearson r %.3f"
          % (1 - (df.demo_score.clip(0, 1) - df.label).abs().mean(), df[["demo_score", "label"]].corr().iloc[0, 1]))
    print("Mean label of the dataset: %.2f   (a score of 0.32 is low)" % lab["interview"].mean())
    print("saved", out)


if __name__ == "__main__":
    main()
