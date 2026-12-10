"""Step 1: download First Impressions V2 from Kaggle and read the labels.

The Kaggle token is read from Colab Secrets (KAGGLE_API_TOKEN, KAGGLE_USERNAME).
If they are missing, it is asked for in a hidden input box. It is never written
to Drive or printed.
"""
import os
import pickle
import subprocess
import zipfile
from getpass import getpass

import pandas as pd

from . import config as C


def kaggle_login():
    """Put the Kaggle credentials in environment variables for this session only."""
    # أولاً: من متغيرات البيئة (Terminal على الماك)
    token = os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")
    username = os.environ.get("KAGGLE_USERNAME")
    if username in ("your_username", ""):
        username = None
    try:
        from google.colab import userdata
        token = token or userdata.get("KAGGLE_API_TOKEN")
        username = username or userdata.get("KAGGLE_USERNAME")
    except Exception:
        pass
    if not token:
        token = getpass("Paste your Kaggle token (hidden): ").strip()
    if not username:
        username = input("Kaggle username (from kaggle.com/<username>, no spaces): ").strip()
    os.environ["KAGGLE_USERNAME"] = username
    if token.startswith("KGAT_"):               # new-style API token
        os.environ["KAGGLE_API_TOKEN"] = token
    else:                                        # older key
        os.environ["KAGGLE_KEY"] = token
    print("Kaggle credentials set for user:", username)


def download_videos():
    """Download and unzip the whole dataset into the temporary work folder (about 30 GB)."""
    target = C.WORK / "fi"
    if any(target.rglob("*.mp4")):
        print("videos already here:", target); return target
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", C.KAGGLE_DATASET,
                    "-p", str(target), "--unzip"], check=True)
    _unzip_nested(target)
    return target


def _unzip_nested(folder):
    """Some parts arrive as zip files inside the dataset: open them (labels need the key)."""
    for z in sorted(folder.rglob("*.zip")):
        out = z.with_suffix("")
        if out.exists():
            continue
        try:
            with zipfile.ZipFile(z) as f:
                f.extractall(out, pwd=C.VAL_KEY.encode())
            print("unzipped", z.name)
        except RuntimeError as e:                       # wrong password: e.g. test labels
            print("could not open", z.name, "->", e)


def _read_pickle(path):
    with open(path, "rb") as fh:
        try:
            return pickle.load(fh)
        except UnicodeDecodeError:                       # files written with Python 2
            fh.seek(0)
            return pickle.load(fh, encoding="latin1")


def read_labels(folder) -> pd.DataFrame:
    """One row per clip: file name, official split, YouTube id and the six scores."""
    rows = []
    for pkl in sorted(folder.rglob("annotation*.pkl")):
        split = ("train" if "train" in pkl.name else "val" if "valid" in pkl.name or "val" in pkl.name
                 else "test")
        data = _read_pickle(pkl)
        clips = data[C.TARGET].keys()
        for clip in clips:
            rows.append({"clip": clip, "split": split, **{t: data[t][clip] for t in C.TRAITS if t in data}})
    labels = pd.DataFrame(rows).drop_duplicates("clip")
    labels["youtube_id"] = labels["clip"].str[:11]       # clips cut from the same video share it
    return labels


def find_videos(folder) -> pd.DataFrame:
    paths = {p.name: str(p) for p in folder.rglob("*.mp4")}
    return pd.DataFrame({"clip": list(paths), "path": list(paths.values())})
