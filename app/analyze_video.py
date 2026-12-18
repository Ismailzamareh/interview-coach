"""Interview Coach — analyse one recorded practice session (the web demo records in the browser).

The same steps as the live demo (app/live_demo.py), run over the recording:
    * every frame: MediaPipe face landmarks -> eye contact, smile, light on the face
    * every 0.25 s: a face crop and a full frame are kept
    * every 3 s (from 5 s on): the last 15 s (16 face crops, 4 frames, the audio) go to the models
      of notebook 07 (CLIP, WavLM, eGeMAPS -> ridge per kind -> stacker) in the scorer process
The result is what app.coach.analyse needs, plus a photo of the participant at each model update.
"""
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import numpy as np

from app.live_demo import N_FACE, N_SCENE, SAMPLE_RATE, STORE_EVERY, UPDATE_EVERY, WINDOW, eye_contact

FPS = 15                 # frames per second used for the analysis
MAX_SECONDS = 120
MOUTH_RANGE = 0.025      # jaw movement (max - min of MediaPipe jawOpen) within 1 s that counts as speaking
SMILE_ON = 0.15          # smile blendshape above this in a frame = a visible smile
TRIM_END = 1.5           # the last seconds (reaching for Finish) are left out of the indicators


class TrackedFaces:
    """Up to 3 faces per frame; keeps following the participant (the largest face when the session starts,
    then the face closest to where the participant was). Returns (face, number_of_faces)."""

    def __init__(self, face_an):
        self.fa, self.prev = face_an, None
        self.lm = None
        if not face_an.fake:
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=face_an.F.model_path()),
                                                num_faces=3, output_face_blendshapes=True,
                                                output_facial_transformation_matrixes=True)
            self.lm = vision.FaceLandmarker.create_from_options(opts)

    def __call__(self, rgb):
        if self.lm is None:
            f = self.fa(rgb)
            return f, (1 if f is not None else 0)
        mp_ = self.fa.mp
        res = self.lm.detect(mp_.Image(image_format=mp_.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        n = len(res.face_landmarks)
        if n == 0:
            return None, 0
        boxes = []
        for pts in res.face_landmarks:
            xs = np.array([p.x for p in pts]); ys = np.array([p.y for p in pts])
            boxes.append(((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, (xs.max() - xs.min()) * (ys.max() - ys.min())))
        if self.prev is None:
            k = int(np.argmax([b[2] for b in boxes]))
        else:
            k = int(np.argmin([(b[0] - self.prev[0]) ** 2 + (b[1] - self.prev[1]) ** 2 for b in boxes]))
        self.prev = boxes[k][:2]
        pts = res.face_landmarks[k]
        blend = {c.category_name: c.score for c in res.face_blendshapes[k]} if res.face_blendshapes else {}
        yaw, pitch, _ = self.fa.F._head_pose(res.facial_transformation_matrixes[k]) \
            if res.facial_transformation_matrixes else (0.0, 0.0, 0.0)
        face = {"xs": np.array([p.x for p in pts]), "ys": np.array([p.y for p in pts]),
                "blend": blend, "yaw": yaw, "pitch": pitch}
        return face, n


def normalise(src, workdir):
    """Any browser recording (webm / mp4) -> mp4 at 15 fps (max 1280 px wide) + 16 kHz mono audio."""
    vid, wav = Path(workdir) / "v.mp4", Path(workdir) / "a.raw"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-t", str(MAX_SECONDS), "-an",
                    "-vf", f"fps={FPS},scale='min(1280,iw)':-2", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "23", str(vid)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-t", str(MAX_SECONDS), "-vn", "-ac", "1",
                    "-ar", str(SAMPLE_RATE), "-f", "s16le", str(wav)], check=True)
    audio = np.frombuffer(wav.read_bytes(), np.int16).astype("float32") / 32768.0 if wav.exists() else np.zeros(0, "float32")
    return vid, audio


def analyse_recording(src, face_an, letterbox, score_window, progress=lambda f: None, ignore=()):
    """src: the uploaded recording. face_an: app.live_demo.FaceAnalyser. letterbox: src.icoach.multimodal.letterbox.
    score_window(job) -> (result, prosody) from the scorer process.
    ignore: (start, end) seconds to leave out of the indicators, e.g. just after "Next question" was pressed,
    when the participant looks down at the screen to click.
    Returns updates, frame_cues, prosody_list, snaps (JPEG bytes, mirrored like the preview)."""
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        vid, audio = normalise(src, tmp)
        cap = cv2.VideoCapture(str(vid))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        duration = n_frames / FPS
        if duration < 8:
            raise ValueError("Recording too short (less than 8 s). / التسجيل قصير جداً.")
        targets = list(np.arange(5.0, duration + 1e-6, UPDATE_EVERY))
        if not targets or targets[-1] < duration - 1.0:
            targets.append(duration)

        track = TrackedFaces(face_an)
        n_faces_log = []
        store = deque()
        eye_hist, smile_hist, light_hist = deque(maxlen=3 * FPS), deque(maxlen=FPS), deque(maxlen=FPS)
        frame_cues = {"eye": [], "smile": [], "light": []}
        jaw, frame_log = [], []          # frame_log: (t, eye, smile, light|None, jaw, counted) for per-question results
        updates, prosody_list, snaps = [], [], []
        last_store, i, ti = -1e9, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = i / FPS
            i += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face, n_faces = track(rgb)
            ec = eye_contact(face)
            b = face["blend"] if face else {}
            sm = (b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2
            eye_hist.append(ec); smile_hist.append(sm)
            counted = now <= duration - TRIM_END and not any(a <= now <= z for a, z in ignore)
            jaw.append(float(b.get("jawOpen", 0.0)))
            if counted:
                frame_cues["eye"].append(ec); frame_cues["smile"].append(sm)
            li = None
            if face is not None:
                h, w = frame.shape[:2]
                x0, x1 = int(face["xs"].min() * w), int(face["xs"].max() * w)
                y0, y1 = int(face["ys"].min() * h), int(face["ys"].max() * h)
                roi = frame[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
                if roi.size:
                    li = float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())
                    light_hist.append(li)
                    if counted:
                        frame_cues["light"].append(li)
            frame_log.append((now, ec, sm, li, jaw[-1], counted, n_faces,
                              float(face["pitch"]) if face is not None else None))
            if now - last_store >= STORE_EVERY:
                last_store = now
                F = face_an.F
                crop = F._crop(rgb, face["xs"], face["ys"]) if face is not None else F._center_crop(rgb)
                store.append((now, crop, letterbox(rgb)))
                while store and store[0][0] < now - WINDOW:
                    store.popleft()

            if ti < len(targets) and now >= targets[ti] - 1e-6:
                ti += 1
                items = list(store)
                fi = np.linspace(0, len(items) - 1, N_FACE).astype(int)
                si = np.linspace(0, len(items) - 1, N_SCENE).astype(int)
                a0 = int(max(0.0, now - WINDOW) * SAMPLE_RATE)
                job = {"faces": [items[k][1] for k in fi], "scenes": [items[k][2] for k in si],
                       "audio": audio[a0:int(now * SAMPLE_RATE)], "t": now}
                result, prosody = score_window(job)
                cues = {"eye": float(np.mean(eye_hist)), "smile": float(np.mean(smile_hist)),
                        "light": float(np.mean(light_hist)) if light_hist else 0.0}
                updates.append({"t": now, **{k + "_pct": v["percentile"] for k, v in result.items()}, **cues})
                prosody_list.append(prosody)
                view = cv2.flip(frame, 1)
                if face is not None:
                    vh, vw = view.shape[:2]
                    col = (120, 200, 90) if ec else (60, 180, 240)
                    for x, y in zip(face["xs"][::3], face["ys"][::3]):
                        cv2.circle(view, (int((1 - x) * vw), int(y * vh)), 2, col, -1, cv2.LINE_AA)
                small = cv2.resize(view, (640, int(640 * view.shape[0] / view.shape[1])))
                snaps.append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
                progress(min(0.99, now / duration))
        cap.release()
    progress(1.0)
    jaw = np.array(jaw) if jaw else np.zeros(FPS)
    wins = [jaw[k:k + FPS] for k in range(0, max(1, len(jaw) - FPS + 1), FPS)]
    active = [float(w.max() - w.min()) > MOUTH_RANGE for w in wins if len(w)]
    sm = np.array(frame_cues["smile"]) if frame_cues["smile"] else np.zeros(1)
    seen = [f[6] for f in frame_log if f[6] >= 1]
    pitches = [abs(f[7]) for f in frame_log if f[7] is not None]
    speech = {"mouth_active": float(np.mean(active)) if active else 0.0,
              "multi_faces": float(np.mean([n >= 2 for n in seen])) if seen else 0.0,
              "pitch_median": float(np.median(pitches)) if pitches else 0.0,
              "jaw_p90": float(np.percentile(jaw, 90)), "jaw_mean": float(jaw.mean()),
              "smile_time": float((sm > SMILE_ON).mean()),
              "audio_db": float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)) if len(audio) else -120.0}
    return {"updates": updates, "frame_cues": frame_cues, "prosody": prosody_list, "snaps": snaps, "frames": frame_log,
            "duration": duration, "speech": speech}
