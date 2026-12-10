"""Paths and constants shared by every step of the project."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("IC_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"            # small files kept on Drive: labels, features, face crops
FACES = DATA / "faces"          # face crops, one tar file per shard
FEATURES = DATA / "features"    # hand-crafted face features, one CSV per shard
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

# big temporary files (videos): on Colab the temporary disk, on a local machine a "raw" folder
# inside the project (ignored by git)
WORK = Path(os.environ.get("IC_WORK", "/content/work" if Path("/content").exists() else ROOT / "raw"))
MULTIMODAL = DATA / "multimodal"   # step 6: audio, text, scene and face features (one file per shard)

KAGGLE_DATASET = "muhammadwaqas786/first-impressions"
VAL_KEY = "zeAzLQN7DnSIexQukc9W"     # published by ChaLearn for the validation labels
TRAITS = ["interview", "extraversion", "agreeableness", "conscientiousness", "neuroticism", "openness"]
TARGET = "interview"                 # main label: "would you invite this person to a job interview?"

N_FRAMES = 16          # frames read per clip for the face features
N_CROPS = 8            # of those, every second one is kept as a face image
CROP_SIZE = 224
SHARD_SIZE = 500       # clips per saved file, so an interrupted run can resume
SEEDS = [13, 42, 2026]


def ensure_dirs():
    for p in [DATA, FACES, FEATURES, MULTIMODAL, RESULTS, FIGURES, MODELS, WORK]:
        p.mkdir(parents=True, exist_ok=True)
