"""Interview Coach — live demo (camera + microphone).

Run from the project folder, inside the virtual environment:

    python -m app.live_demo                     # camera 0 and the default microphone
    python -m app.live_demo --camera 1          # another camera
    python -m app.live_demo --video my.mp4      # a recorded video instead of the camera

Keys:  q = quit and save the session report    r = start a new session    space = pause

What is shown (everything comes from the models and features of notebooks 05-07):
    * left:  the camera, the face landmarks (MediaPipe) and live cues: eye contact, smile,
             voice level, light on the face
    * right: the network that makes the decision: features of each kind of information
             -> one expert model per kind -> the stacking layer -> the impression score.
             Node colours show whether that part is above (green) or below (red) the dataset average.
    * gauges: how people would perceive the speaker, as a percentile of the 10,000 dataset clips:
             interview impression, calm (emotional stability), energy (extraversion)
    * tips:  only cues that differ between the top and bottom quarter of the dataset

It is not a lie or stress detector: the model only learned how strangers rated 15-second videos.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS_PATH = ROOT / "models" / "demo_models.npz"

SAMPLE_RATE = 16000
WINDOW = 15.0            # seconds the models look at (the dataset clips are 15 s)
UPDATE_EVERY = 3.0       # a new score every 3 s
STORE_EVERY = 0.25       # keep a face crop and a full frame every 0.25 s
N_FACE, N_SCENE = 16, 4  # same as step 6
W, H = 1280, 720

# ---------------------------------------------------------------- colours (BGR)
BG = (24, 22, 20); PANEL = (38, 35, 32); TEXT = (235, 235, 235); DIM = (150, 150, 150)
GREEN = (120, 200, 90); RED = (80, 90, 230); AMBER = (60, 180, 240); BLUE = (230, 170, 80)


# ---------------------------------------------------------------- text (Arabic needs PIL + reshaping)
class TextLayer:
    """Collect text for this frame, then draw it all at once with PIL (OpenCV cannot draw Arabic)."""

    FONT_CANDIDATES = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/GeezaPro.ttc", "/System/Library/Fonts/SFArabic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    def __init__(self):
        from PIL import ImageFont
        self.ImageFont = ImageFont
        self.path = next((p for p in self.FONT_CANDIDATES if Path(p).exists()), None)
        self.fonts = {}
        from PIL import features
        self.raqm = features.check("raqm")                     # Pillow can shape Arabic by itself
        if self.raqm:
            self.shape = lambda s: s
        else:
            try:
                import arabic_reshaper
                from bidi.algorithm import get_display
                self.shape = lambda s: get_display(arabic_reshaper.reshape(s))
            except ImportError:                                # no Arabic support: English only
                self.shape = None
        self.items = []

    def font(self, size):
        if size not in self.fonts:
            self.fonts[size] = (self.ImageFont.truetype(self.path, size) if self.path
                                else self.ImageFont.load_default())
        return self.fonts[size]

    def add(self, text, xy, size=16, color=TEXT, arabic=False, anchor="la"):
        rtl = False
        if arabic:
            if self.shape is None:
                return
            text, rtl = self.shape(text), self.raqm
        self.items.append((text, xy, size, color, anchor, rtl))

    def draw(self, img):
        from PIL import Image, ImageDraw
        pil = Image.fromarray(img[:, :, ::-1])
        d = ImageDraw.Draw(pil)
        for text, xy, size, color, anchor, rtl in self.items:
            kw = {"direction": "rtl", "language": "ar"} if rtl else {}
            d.text(xy, text, font=self.font(size), fill=color[::-1], anchor=anchor, **kw)
        self.items = []
        return np.asarray(pil)[:, :, ::-1].copy()


# ---------------------------------------------------------------- audio sources
class MicAudio:
    """Microphone -> the last 15.5 s of sound in a ring buffer."""

    def __init__(self):
        import sounddevice as sd
        self.buf = deque(maxlen=int(SAMPLE_RATE * (WINDOW + 0.5)))
        self.lock = threading.Lock()
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                     callback=self._cb, blocksize=1024)
        self.stream.start()

    def _cb(self, data, frames, t, status):
        with self.lock:
            self.buf.extend(data[:, 0])

    def last(self, seconds):
        with self.lock:
            a = np.array(self.buf, dtype="float32")
        return a[-int(seconds * SAMPLE_RATE):]

    def close(self):
        self.stream.stop(); self.stream.close()


class FileAudio:
    """Sound of a video file, read once with ffmpeg; `now` is the video time."""

    def __init__(self, path):
        raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE),
                              "-f", "s16le", "-"], capture_output=True).stdout
        self.audio = np.frombuffer(raw, np.int16).astype("float32") / 32768.0
        self.now = 0.0

    def last(self, seconds):
        end = int(self.now * SAMPLE_RATE)
        return self.audio[max(0, end - int(seconds * SAMPLE_RATE)):end]

    def close(self):
        pass


# ---------------------------------------------------------------- face analysis (MediaPipe, this process)
class FaceAnalyser:
    def __init__(self, fake=False):
        self.fake = fake
        if not fake:
            import mediapipe as mp_
            from src.icoach import faces as F
            self.mp, self.F = mp_, F
            self.lm = F._get_landmarker()
        else:
            from src.icoach import faces as F
            self.F = F

    def __call__(self, rgb):
        """Landmarks (normalised x, y), blendshapes and head pose for one frame, or None."""
        if self.fake:                                          # a fixed oval in the centre (tests only)
            a = np.linspace(0, 2 * np.pi, 120)
            xs, ys = 0.5 + 0.12 * np.cos(a), 0.45 + 0.18 * np.sin(a)
            return {"xs": xs, "ys": ys, "blend": {"mouthSmileLeft": 0.3, "mouthSmileRight": 0.3},
                    "yaw": 5.0, "pitch": 3.0}
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            return None
        pts = res.face_landmarks[0]
        blend = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
        yaw, pitch, _ = self.F._head_pose(res.facial_transformation_matrixes[0]) \
            if res.facial_transformation_matrixes else (0.0, 0.0, 0.0)
        return {"xs": np.array([p.x for p in pts]), "ys": np.array([p.y for p in pts]),
                "blend": blend, "yaw": yaw, "pitch": pitch}


def eye_contact(face):
    """1 if the head and the eyes point at the camera in this frame."""
    if face is None:
        return 0.0
    b = face["blend"]
    gaze = max([b.get(k, 0.0) for k in ["eyeLookOutLeft", "eyeLookOutRight", "eyeLookInLeft",
                                         "eyeLookInRight", "eyeLookUpLeft", "eyeLookDownLeft"]] or [0.0])
    return float(abs(face["yaw"]) < 15 and abs(face["pitch"]) < 15 and gaze < 0.55)


# ---------------------------------------------------------------- drawing helpers
def bar(img, x, y, w, h, value, color, label_layer=None, label="", label_ar="", right_text=""):
    import cv2
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 56, 52), -1)
    cv2.rectangle(img, (x, y), (x + int(w * float(np.clip(value, 0, 1))), y + h), color, -1)
    if label_layer is not None:
        label_layer.add(label, (x, y - 20), 15, TEXT)
        if label_ar:
            label_layer.add(label_ar, (x + w, y - 20), 14, DIM, arabic=True, anchor="ra")
        if right_text:
            label_layer.add(right_text, (x + w - 4, y + h // 2), 13, BG, anchor="rm")


def z_colour(z):
    """Green when above the dataset average, red when below."""
    t = float(np.clip((z + 2) / 4, 0, 1))
    return tuple(int(RED[i] * (1 - t) + GREEN[i] * t) for i in range(3))


def draw_network(img, txt, x0, y0, w, h, result, phase):
    """Features -> expert per kind -> stacking -> impression. Edge width = stacking weight."""
    import cv2
    names = ["face", "scene", "voice", "prosody", "all"]
    labels = {"face": ("Face", "الوجه"), "scene": ("Scene", "المشهد"), "voice": ("Voice", "الصوت"),
              "prosody": ("Prosody", "النبرة"), "all": ("All", "الكل")}
    r = result["interview"] if result else None
    col_in, col_exp, col_out = x0 + 40, x0 + int(w * 0.48), x0 + w - 60
    ys = [y0 + 30 + i * (h - 60) / (len(names) - 1) for i in range(len(names))]
    out_xy = (col_out, int(y0 + h / 2))
    for i, n in enumerate(names):
        y = int(ys[i])
        # input feature dots (a small picture of the feature vector)
        for k in range(6):
            yy = y + (k - 2.5) * 7
            v = 0.5 + 0.5 * math.sin(phase * 2 + i * 1.3 + k)
            cv2.circle(img, (col_in, int(yy)), 3, tuple(int(c * (0.4 + 0.6 * v)) for c in BLUE), -1)
            cv2.line(img, (col_in + 4, int(yy)), (col_exp - 16, y), (70, 66, 62), 1, cv2.LINE_AA)
        z = r["z_parts"][n] if r else 0.0
        wgt = r["weights"][n] if r else 0.2
        thick = max(1, int(1 + wgt * 9))
        cv2.line(img, (col_exp + 16, y), out_xy, (95, 90, 85), thick, cv2.LINE_AA)
        if wgt > 0.01:                                         # a pulse travelling to the output
            f = (phase * 0.6 + i * 0.17) % 1.0
            px = int(col_exp + 16 + (out_xy[0] - col_exp - 16) * f)
            py = int(y + (out_xy[1] - y) * f)
            cv2.circle(img, (px, py), 3 + int(wgt * 4), AMBER, -1, cv2.LINE_AA)
        cv2.circle(img, (col_exp, y), 15, z_colour(z) if r else (90, 86, 82), -1, cv2.LINE_AA)
        cv2.circle(img, (col_exp, y), 15, (200, 200, 200), 1, cv2.LINE_AA)
        txt.add(labels[n][0], (col_exp + 22, y - 18), 13, TEXT)
        txt.add(labels[n][1], (col_exp + 22, y + 2), 12, DIM, arabic=True)
        if r:
            txt.add(f"w={wgt:.2f}", (col_exp - 22, y + 20), 11, DIM)
    score = r["percentile"] / 100 if r else 0
    cv2.circle(img, out_xy, 30, z_colour((score - 0.5) * 4) if r else (90, 86, 82), -1, cv2.LINE_AA)
    cv2.circle(img, out_xy, 30, (220, 220, 220), 2, cv2.LINE_AA)
    txt.add(f"{r['score']:.2f}" if r else "...", out_xy, 16, BG if r else TEXT, anchor="mm")
    txt.add("Impression", (out_xy[0], out_xy[1] + 46), 13, TEXT, anchor="mm")
    txt.add("الانطباع", (out_xy[0], out_xy[1] + 64), 12, DIM, arabic=True, anchor="mm")
    txt.add("features", (col_in, y0 + h + 18), 11, DIM, anchor="mm")
    txt.add("experts (Ridge)", (col_exp, y0 + h + 18), 11, DIM, anchor="mm")
    txt.add("stacking", ((col_exp + col_out) // 2 + 20, y0 + h + 18), 11, DIM, anchor="mm")


def tips_from(cues, prosody):
    """Practical tips, only for cues that separate high and low scorers in the dataset."""
    tips = []
    if cues["eye"] < 0.6:
        tips.append(("Look at the camera more", "انظر إلى الكاميرا أكثر"))
    if cues["light"] < 85:
        tips.append(("More light on your face (raters reward it)", "إضاءة أكثر على وجهك (المقيّمون يكافئونها)"))
    if cues["smile"] < 0.08:
        tips.append(("A light smile helps", "ابتسامة خفيفة تساعد"))
    for key, en, ar in [("loudness", "Speak a little louder", "ارفع صوتك قليلاً"),
                        ("pitch_variation", "Vary your tone more", "نوّع نبرة صوتك أكثر"),
                        ("syllable_rate", "Keep a steady speaking pace", "حافظ على سرعة كلام ثابتة")]:
        p = prosody.get(key)
        if p and abs(p["top25"] - p["bottom25"]) > 0.05 * (abs(p["top25"]) + 1e-6):
            good_is_high = p["top25"] > p["bottom25"]
            mid = (p["top25"] + p["bottom25"]) / 2
            if (good_is_high and p["you"] < mid) or (not good_is_high and p["you"] > mid):
                tips.append((en, ar))
    p = prosody.get("pause_length")
    if p and p["top25"] < p["bottom25"] and p["you"] > (p["top25"] + p["bottom25"]) / 2:
        tips.append(("Shorter pauses", "توقفات أقصر"))
    return tips[:3]


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=str, default=None, help="use a video file instead of the camera")
    ap.add_argument("--headless", type=str, default=None, help="write the screen to this mp4 instead of a window")
    ap.add_argument("--fake", action="store_true", help="random models (testing the screen only)")
    args = ap.parse_args()

    # 1. heavy models in their own process (they take ~30 s to load; the camera starts meanwhile)
    ctx = mp.get_context("spawn")
    req_q, res_q = ctx.Queue(maxsize=1), ctx.Queue()
    from app.scorer import scorer_main
    worker = ctx.Process(target=scorer_main, args=(req_q, res_q, str(MODELS_PATH), args.fake), daemon=True)
    worker.start()

    import cv2
    from src.icoach.multimodal import letterbox
    face_an = FaceAnalyser(fake=args.fake)
    txt = TextLayer()

    if args.video:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        audio = FileAudio(args.video)
    else:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        fps = None
        ok, _ = cap.read()
        if not ok:                                             # usually: macOS has not allowed the camera yet
            print("\nCamera not available. Allow it: System Settings > Privacy & Security > Camera > Terminal (on),"
                  "\nand also Microphone > Terminal (on). Then close Terminal completely and start again."
                  "\nالكاميرا غير متاحة: فعّل Terminal في إعدادات النظام > الخصوصية والأمان > الكاميرا والميكروفون، ثم أغلق Terminal وشغّل من جديد.")
            req_q.put("stop"); cap.release()
            return
        audio = MicAudio()
    writer = None
    if args.headless:
        writer = cv2.VideoWriter(args.headless, cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))

    store = deque()                 # (t, face_crop, scene, found)
    eye_hist, smile_hist, light_hist = deque(maxlen=90), deque(maxlen=90), deque(maxlen=30)
    ready, busy, result, prosody, last_send, latency = False, False, None, {}, -1e9, 0.0
    session, t_start, last_store, paused, frame_i = [], time.time(), -1e9, False, 0
    sess_dir = ROOT / "app" / "sessions" / time.strftime("%Y%m%d_%H%M%S")

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            now = frame_i / fps if fps else time.time() - t_start
            if args.video:
                audio.now = now
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face = face_an(rgb)

            # live cues (smoothed over ~3 s)
            eye_hist.append(eye_contact(face))
            b = face["blend"] if face else {}
            smile_hist.append((b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2)
            if face is not None:
                h, w = frame.shape[:2]
                x0, x1 = int(face["xs"].min() * w), int(face["xs"].max() * w)
                y0, y1 = int(face["ys"].min() * h), int(face["ys"].max() * h)
                roi = frame[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
                if roi.size:
                    light_hist.append(float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean()))
            snd = audio.last(0.3)
            level_db = 20 * math.log10(float(np.sqrt(np.mean(snd ** 2))) + 1e-6) if len(snd) else -80
            cues = {"eye": float(np.mean(eye_hist)) if eye_hist else 0, "smile": float(np.mean(smile_hist)) if smile_hist else 0,
                    "light": float(np.mean(light_hist)) if light_hist else 0, "level": level_db}

            # keep a face crop and a full frame every 0.25 s (what the models need, in time order)
            if now - last_store >= STORE_EVERY:
                last_store = now
                crop = face_an.F._crop(rgb, face["xs"], face["ys"]) if face is not None else face_an.F._center_crop(rgb)
                store.append((now, crop, letterbox(rgb), face is not None))
                while store and store[0][0] < now - WINDOW:
                    store.popleft()

            # messages from the scorer
            try:
                while True:
                    msg = res_q.get_nowait()
                    if msg.get("ready"):
                        ready = True
                    else:
                        result, prosody, latency, busy = msg["result"], msg["prosody"], msg["seconds"], False
                        session.append({"t": msg["t"], **{k: v["score"] for k, v in result.items()},
                                        **{k + "_pct": v["percentile"] for k, v in result.items()}, **cues})
            except queue.Empty:
                pass

            # send a new 15-second window every 3 s
            span = store[-1][0] - store[0][0] if len(store) > 1 else 0
            if ready and not busy and now - last_send >= UPDATE_EVERY and span >= 5:
                items = list(store)
                fi = np.linspace(0, len(items) - 1, N_FACE).astype(int)
                si = np.linspace(0, len(items) - 1, N_SCENE).astype(int)
                job = {"faces": [items[i][1] for i in fi], "scenes": [items[i][2] for i in si],
                       "audio": audio.last(span), "t": now}
                try:
                    req_q.put_nowait(job); busy, last_send = True, now
                except queue.Full:
                    pass
                if args.video and args.fake:
                    time.sleep(0.05)                           # let the fake scorer answer (tests)

        # ------------------------------------------------ draw the screen
        canvas = np.full((H, W, 3), BG, np.uint8)
        view = cv2.flip(frame, 1)                              # mirror, like a selfie camera
        vh, vw = view.shape[:2]
        s = min(740 / vw, 555 / vh)
        view = cv2.resize(view, (int(vw * s), int(vh * s)))
        ox, oy = 20, 70
        if face is not None:                                    # face landmarks (mirrored)
            colour = GREEN if eye_hist and eye_hist[-1] else AMBER
            for x, y in zip(face["xs"][::4], face["ys"][::4]):
                cv2.circle(view, (int((1 - x) * view.shape[1]), int(y * view.shape[0])), 1, colour, -1)
        canvas[oy:oy + view.shape[0], ox:ox + view.shape[1]] = view

        txt.add("Interview Coach — live", (20, 18), 24, TEXT)
        txt.add("مدرّب المقابلات — مباشر", (760, 20), 20, DIM, arabic=True, anchor="ra")
        status = ("analysing..." if busy else f"updated {latency:.1f}s") if ready else "loading models (~30 s)..."
        txt.add(status, (20, 48), 13, DIM)

        # live cues under the camera
        y_c = oy + view.shape[0] + 34
        for k, (val, col, en, ar, right) in enumerate([
                (cues["eye"], GREEN, "Eye contact", "النظر", f"{cues['eye']*100:.0f}%"),
                (min(cues["smile"] / 0.5, 1), GREEN, "Smile", "الابتسامة", ""),
                ((cues["level"] + 60) / 50, BLUE, "Voice", "الصوت", f"{cues['level']:.0f} dB"),
                (cues["light"] / 200, AMBER, "Light", "الإضاءة", f"{cues['light']:.0f}")]):
            bar(canvas, 20 + k * 190, y_c, 170, 12, val, col, txt, en, ar, right)

        # right panel
        cv2.rectangle(canvas, (790, 60), (1265, 705), PANEL, -1)
        txt.add("How the model decides", (805, 70), 16, TEXT)
        txt.add("كيف يقرر النموذج", (1250, 70), 15, DIM, arabic=True, anchor="ra")
        draw_network(canvas, txt, 800, 100, 450, 270, result, time.time())

        y_g = 430
        txt.add("Perceived by viewers (percentile of 10,000 clips)", (805, y_g - 22), 13, DIM)
        for k, (key, en, ar, col) in enumerate([("interview", "Interview impression", "انطباع المقابلة", GREEN),
                                                ("neuroticism", "Calm", "الهدوء", BLUE),
                                                ("extraversion", "Energy", "الحيوية", AMBER)]):
            pct = result[key]["percentile"] if result else 0
            bar(canvas, 805, y_g + 26 + k * 48, 440, 16, pct / 100, col, txt, en, ar, f"{pct:.0f}%" if result else "")

        txt.add("Tips", (805, 590), 15, TEXT)
        txt.add("نصائح", (1250, 590), 15, DIM, arabic=True, anchor="ra")
        for k, (en, ar) in enumerate(tips_from(cues, prosody)[:2] if result else []):
            txt.add("• " + en, (805, 614 + k * 40), 13, TEXT)
            txt.add(ar, (1250, 632 + k * 40), 13, DIM, arabic=True, anchor="ra")
        txt.add("Perceived first impression only — not a lie or stress detector.  q: quit   r: reset   space: pause",
                (20, 700), 12, DIM)
        canvas = txt.draw(canvas)

        if writer is not None:
            writer.write(canvas)
        else:
            cv2.imshow("Interview Coach", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                session, store = [], deque()
            if key == ord(" "):
                paused = not paused

    # ------------------------------------------------ session report
    req_q.put("stop")
    cap.release(); audio.close()
    if writer is not None:
        writer.release()
    else:
        cv2.destroyAllWindows()
    if session:
        sess_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sess_dir / "last_screen.png"), canvas)
        json.dump(session, open(sess_dir / "scores.json", "w"), indent=1)
        mean = {k: float(np.mean([s[k] for s in session])) for k in session[0] if k != "t"}
        print("\nSession summary (average over", len(session), "updates):")
        for k in ["interview", "interview_pct", "neuroticism_pct", "extraversion_pct", "eye", "smile", "light"]:
            print(f"  {k:18s} {mean[k]:.3f}")
        print("Saved in", sess_dir)


if __name__ == "__main__":
    main()
