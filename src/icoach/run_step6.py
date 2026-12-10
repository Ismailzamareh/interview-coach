"""Step 6 from the Terminal (local machine):

    python -m src.icoach.run_step6            # uses 6 CPU workers
    python -m src.icoach.run_step6 --workers 4

Safe to stop and start again: finished parts are kept and skipped.
"""
import argparse
import time

from . import config as C
from . import download as D
from . import multimodal as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    C.ensure_dirs()
    t0 = time.time()

    # 1. videos (about 30 GB, kept in the project's "raw" folder, never uploaded)
    if not any(C.WORK.rglob("*.mp4")):
        D.kaggle_login()
    fi_dir = D.download_videos()

    # 2. labels (also keeps the official split) and transcripts
    labels = D.read_labels(fi_dir)
    labels.to_csv(C.DATA / "labels.csv", index=False)
    transcripts = M.read_transcripts(fi_dir)
    transcripts.to_csv(C.DATA / "transcripts.csv", index=False)
    print("labels:", len(labels), "| transcripts:", len(transcripts))

    # 3. audio, scene and face features, 500 clips at a time
    videos = D.find_videos(fi_dir)
    videos = videos[videos["clip"].isin(labels["clip"])]
    M.run(videos, workers=args.workers)

    # 4. what was said: the dataset files if present, otherwise the Whisper text saved in each shard
    if not len(transcripts):
        mm = M.load_multimodal()
        transcripts = mm[["clip", "text"]]
        transcripts.to_csv(C.DATA / "transcripts.csv", index=False)
        print("transcripts from Whisper:", len(transcripts))
    M.text_embeddings(transcripts)
    print(f"Step 6 finished in {(time.time() - t0) / 60:.0f} minutes. Results in {C.MULTIMODAL}")


if __name__ == "__main__":
    main()
