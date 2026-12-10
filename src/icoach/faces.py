"""Step 2: read frames from each clip, find the face, and save two things:

  * face crops (8 per clip, 224x224 JPEG) for the deep models
  * hand-crafted features per clip for the simple baseline:
      head pose (yaw, pitch, roll), 52 facial expression scores from MediaPipe
      (smile, blink, gaze direction, brows, ...), face size and position,
      averaged over 16 frames, plus their spread and how much the head moves.

Work is saved every SHARD_SIZE clips, so a stopped Colab session resumes.
"""
import io
import math
import shutil
import tarfile
import urllib.request
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from . import config as C

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
_landmarker = None


def model_path():
    path = C.WORK / "face_landmarker.task"
    if not path.exists():
        urllib.request.urlretrieve(MODEL_URL, path)
    return str(path)


def _get_landmarker():
    """One MediaPipe face landmarker per worker process."""
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path()),
                                            num_faces=1, output_face_blendshapes=True,
                                            output_facial_transformation_matrixes=True)
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


def read_frames(path, n=C.N_FRAMES):
    """n frames spread evenly over the clip, as RGB arrays.

    The video is read once from start to the last needed frame (grab is cheap);
    jumping to each frame instead is several times slower for these videos.
    """
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = list(np.linspace(0, max(total - 1, 0), n).astype(int))
    frames = []
    for idx in range(wanted[-1] + 1 if wanted else 0):
        if not cap.grab():
            break
        while wanted and idx == wanted[0]:                   # the same index can repeat in very short clips
            ok, frame = cap.retrieve()
            if ok:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            wanted.pop(0)
    cap.release()
    return frames


def _head_pose(matrix):
    """Yaw, pitch, roll in degrees from MediaPipe's 4x4 face transformation matrix."""
    r = np.asarray(matrix)[:3, :3]
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


def _crop(frame, xs, ys, size=C.CROP_SIZE, margin=1.4):
    """Square crop around the face landmarks, a little larger than the face."""
    h, w = frame.shape[:2]
    cx, cy = (xs.min() + xs.max()) / 2 * w, (ys.min() + ys.max()) / 2 * h
    side = max((xs.max() - xs.min()) * w, (ys.max() - ys.min()) * h) * margin
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    return cv2.resize(frame[y0:y1, x0:x1], (size, size))


def _center_crop(frame, size=C.CROP_SIZE):
    h, w = frame.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(frame[y0:y0 + s, x0:x0 + s], (size, size))


def process_clip(path):
    """Return (per-frame feature rows, list of JPEG bytes) for one clip."""
    import mediapipe as mp
    lm = _get_landmarker()
    rows, crops = [], []
    for i, frame in enumerate(read_frames(path)):
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame)))
        row = {"frame": i, "face_found": bool(res.face_landmarks)}
        if res.face_landmarks:
            pts = res.face_landmarks[0]
            xs, ys = np.array([p.x for p in pts]), np.array([p.y for p in pts])
            row["yaw"], row["pitch"], row["roll"] = _head_pose(res.facial_transformation_matrixes[0])
            row["face_width"] = float(xs.max() - xs.min())             # bigger = closer to camera
            row["face_cx"], row["face_cy"] = float(xs.mean()), float(ys.mean())
            for b in res.face_blendshapes[0]:
                row[b.category_name] = b.score
            crop = _crop(frame, xs, ys)
        else:
            crop = _center_crop(frame)
        rows.append(row)
        if i % 2 == 0 and len(crops) < C.N_CROPS:                    # keep every second frame
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 90])
            crops.append(jpg.tobytes())
    return rows, crops


def summarise(clip, rows):
    """Per-clip features: mean and spread over frames, and head movement."""
    f = pd.DataFrame(rows)
    out = {"clip": clip, "n_frames": len(f), "face_rate": f["face_found"].mean() if len(f) else 0.0}
    f = f[f["face_found"]] if "face_found" in f else f
    num = f.drop(columns=["frame", "face_found"], errors="ignore")
    for col in num.columns:
        out[f"{col}_mean"] = num[col].mean()
        out[f"{col}_std"] = num[col].std()
    for col in ["yaw", "pitch", "roll"]:
        if col in f:
            out[f"{col}_motion"] = f[col].diff().abs().mean()             # how much the head moves
    return out


def _work(item):
    clip, path = item
    try:
        rows, crops = process_clip(path)
        return clip, rows, crops, None
    except Exception as e:                                            # a broken video should not stop the run
        return clip, [], [], str(e)


def run(videos: pd.DataFrame, workers=2):
    """Process all clips shard by shard; shards already on Drive are skipped."""
    C.ensure_dirs()
    model_path()                                                      # download the model once
    videos = videos.sort_values("clip").reset_index(drop=True)
    n_shards = math.ceil(len(videos) / C.SHARD_SIZE)
    for s in range(n_shards):
        feat_path, tar_path = C.FEATURES / f"shard_{s:03d}.csv", C.FACES / f"shard_{s:03d}.tar"
        if feat_path.exists() and tar_path.exists():
            continue
        part = videos.iloc[s * C.SHARD_SIZE:(s + 1) * C.SHARD_SIZE]
        feats, errors = [], []
        tmp = C.WORK / tar_path.name
        with Pool(workers) as pool, tarfile.open(tmp, "w") as tar:
            for clip, rows, crops, err in pool.imap_unordered(_work, zip(part["clip"], part["path"])):
                if err:
                    errors.append((clip, err)); continue
                feats.append(summarise(clip, rows))
                for k, jpg in enumerate(crops):
                    info = tarfile.TarInfo(f"{clip}/{k}.jpg"); info.size = len(jpg)
                    tar.addfile(info, io.BytesIO(jpg))
        shutil.move(str(tmp), str(tar_path))                             # local disk -> Drive
        pd.DataFrame(feats).to_csv(feat_path, index=False)
        print(f"shard {s + 1}/{n_shards}: {len(feats)} clips, {len(errors)} errors")


def load_features() -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in sorted(C.FEATURES.glob("shard_*.csv"))], ignore_index=True)


def load_crops(clip_ids=None):
    """Dict clip -> list of RGB arrays, read from the tar shards."""
    out = {}
    for tar_path in sorted(C.FACES.glob("shard_*.tar")):
        with tarfile.open(tar_path) as tar:
            for m in tar.getmembers():
                clip = m.name.split("/")[0]
                if clip_ids is not None and clip not in clip_ids:
                    continue
                img = cv2.imdecode(np.frombuffer(tar.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
                out.setdefault(clip, []).append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return out
