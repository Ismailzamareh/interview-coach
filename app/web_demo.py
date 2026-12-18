"""Interview Coach — web demo (camera + microphone, in the browser).

Run from the project folder, inside the virtual environment:

    python -m app.web_demo                    # camera 0, opens http://127.0.0.1:8765
    python -m app.web_demo --camera 1
    python -m app.web_demo --video my.mp4     # a recorded video instead of the camera

The camera, the microphone and the models run here in Python (same pipeline as app/live_demo.py);
the browser only shows the page. A practice session ends with a report: indicators, an analysis,
recommendations and the participant's own photo at the weakest and the strongest moment.
The report can be sent to the participant on WhatsApp (wa.me link + the report picture on the clipboard).

Nothing is saved unless the participant ticks the consent box. Saved sessions go to app/sessions/
(ignored by git).
"""
import argparse
import atexit
import io
import json
import math
import multiprocessing as mp
import platform
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.live_demo import (FaceAnalyser, FileAudio, MicAudio, MODELS_PATH, N_FACE, N_SCENE, STORE_EVERY,
                           UPDATE_EVERY, WINDOW, eye_contact, tips_from)
from app import coach, report_card

STATIC = Path(__file__).resolve().parent / "static"
SESSIONS = ROOT / "app" / "sessions"
MIN_UPDATES = 2                      # at least two model updates (about 20 s) before a report


def wa_number(cc, phone):
    """Country code + local number -> digits for wa.me (e.g. 970 + 0599123456 -> 970599123456)."""
    cc = re.sub(r"\D", "", cc or "")
    ph = re.sub(r"\D", "", phone or "")
    if ph.startswith("00"):
        ph = ph[2:]
    if cc and ph.startswith(cc):
        return ph
    return cc + ph.lstrip("0")


class Engine:
    """The camera loop in a background thread; the web server reads its state."""

    def __init__(self, args):
        import cv2
        self.cv2 = cv2
        self.args = args
        ctx = mp.get_context("spawn")
        self.req_q, self.res_q = ctx.Queue(maxsize=1), ctx.Queue()
        from app.scorer import scorer_main
        self.worker = ctx.Process(target=scorer_main, args=(self.req_q, self.res_q, str(MODELS_PATH), args.fake),
                                  daemon=True)
        self.worker.start()

        from src.icoach.multimodal import letterbox
        self.letterbox = letterbox
        self.face_an = FaceAnalyser(fake=args.fake)
        if args.video:
            self.cap = cv2.VideoCapture(args.video)
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            self.audio = FileAudio(args.video)
        else:
            self.cap = cv2.VideoCapture(args.camera)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.fps = None
            ok, _ = self.cap.read()
            if not ok:
                raise SystemExit(
                    "\nCamera not available. Allow it: System Settings > Privacy & Security > Camera > Terminal (on),"
                    "\nand Microphone > Terminal (on). Then close Terminal completely and start again."
                    "\nالكاميرا غير متاحة: فعّل Terminal في إعدادات النظام > الخصوصية والأمان > الكاميرا والميكروفون.")
            self.audio = MicAudio()

        self.lock = threading.Lock()
        self.frame_cv = threading.Condition()
        self.jpeg = None
        self.running = True
        self.state = {"ready": False, "busy": False, "latency": 0.0, "face": False, "cues": {},
                      "result": None, "tips": []}
        self.reset_session()
        self.reports = {}                   # id -> {"png": bytes, "dir": Path|None, ...}
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------ session
    def reset_session(self):
        self.session = {"active": False, "participant": None, "t0": None, "updates": [], "prosody": [],
                        "snaps": [], "frame_cues": {"eye": [], "smile": [], "light": []}}

    def start_session(self, participant):
        with self.lock:
            self.reset_session()
            self.session.update(active=True, participant=participant, t0=time.time())

    def stop_session(self):
        with self.lock:
            s = self.session
            s["active"] = False
            if len(s["updates"]) < MIN_UPDATES:
                return None, "Too short: speak for at least 20 seconds. / الجلسة قصيرة: تحدّث 20 ثانية على الأقل."
            report = coach.analyse(s["updates"], s["frame_cues"], s["prosody"])
            p = s["participant"]
            consent = bool(p.get("consent"))
            worst_img = best_img = None
            if consent and s["snaps"]:
                from PIL import Image
                worst_img = Image.open(io.BytesIO(s["snaps"][report["worst"]["i"]]))
                best_img = Image.open(io.BytesIO(s["snaps"][report["best"]["i"]]))
            name = p.get("name") or "Participant"
            card = report_card.build(report, name, worst_img, best_img)
            png = report_card.to_png_bytes(card)
            rid = time.strftime("%Y%m%d_%H%M%S")
            text = coach.whatsapp_text(name, report)
            number = wa_number(p.get("cc"), p.get("phone"))
            entry = {"png": png, "dir": None, "report": report, "text": text, "number": number, "name": name}
            if consent:
                d = SESSIONS / (rid + "_" + re.sub(r"[^\w\-]+", "_", name)[:40])
                d.mkdir(parents=True, exist_ok=True)
                (d / "report.png").write_bytes(png)
                (d / "message.txt").write_text(text, encoding="utf-8")
                json.dump({"participant": {"name": name, "phone": number}, "report": report},
                          open(d / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                if worst_img is not None:
                    worst_img.save(d / "weakest_moment.jpg"); best_img.save(d / "best_moment.jpg")
                entry["dir"] = d
            self.reports[rid] = entry
            q = urllib.parse.quote(text)
            links = {"wa_me": f"https://wa.me/{number}?text={q}" if number else None,
                     "web": f"https://web.whatsapp.com/send?phone={number}&text={q}" if number else None,
                     "app": f"whatsapp://send?phone={number}&text={q}" if number else None}
            return {"id": rid, "report": report, "text": text, "links": links, "saved": str(entry["dir"] or ""),
                    "consent": consent}, None

    def copy_to_clipboard(self, rid):
        """Put the report picture on the macOS clipboard, ready for Cmd+V in WhatsApp."""
        e = self.reports.get(rid)
        if not e:
            return False, "unknown report"
        path = e["dir"] / "report.png" if e["dir"] else None
        if path is None:
            tmp = SESSIONS / "_tmp"; tmp.mkdir(parents=True, exist_ok=True)
            path = tmp / "report.png"; path.write_bytes(e["png"])
        if platform.system() != "Darwin":
            return False, "clipboard copy works on macOS only; use Download"
        script = f'set the clipboard to (read (POSIX file "{path}") as «class PNGf»)'
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        return r.returncode == 0, r.stderr.strip()

    # ------------------------------------------------------------ camera loop
    def loop(self):
        cv2, args = self.cv2, self.args
        store = deque()
        eye_hist, smile_hist, light_hist = deque(maxlen=90), deque(maxlen=30), deque(maxlen=30)
        last_send, last_store, frame_i, t_start = -1e9, -1e9, 0, time.time()
        prosody = {}
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if args.video:                                   # loop the test video
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); frame_i = 0; store.clear(); last_send = -1e9
                    continue
                time.sleep(0.05); continue
            frame_i += 1
            now = frame_i / self.fps if self.fps else time.time() - t_start
            if args.video:
                self.audio.now = now
                time.sleep(1 / self.fps)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face = self.face_an(rgb)

            ec = eye_contact(face)
            eye_hist.append(ec)
            b = face["blend"] if face else {}
            sm = (b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2
            smile_hist.append(sm)
            li = None
            if face is not None:
                h, w = frame.shape[:2]
                x0, x1 = int(face["xs"].min() * w), int(face["xs"].max() * w)
                y0, y1 = int(face["ys"].min() * h), int(face["ys"].max() * h)
                roi = frame[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
                if roi.size:
                    li = float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())
                    light_hist.append(li)
            snd = self.audio.last(0.3)
            level_db = 20 * math.log10(float(np.sqrt(np.mean(snd ** 2))) + 1e-6) if len(snd) else -80
            cues = {"eye": float(np.mean(eye_hist)) if eye_hist else 0.0,
                    "smile": float(np.mean(smile_hist)) if smile_hist else 0.0,
                    "light": float(np.mean(light_hist)) if light_hist else 0.0, "level": level_db}

            if now - last_store >= STORE_EVERY:
                last_store = now
                F = self.face_an.F
                crop = F._crop(rgb, face["xs"], face["ys"]) if face is not None else F._center_crop(rgb)
                store.append((now, crop, self.letterbox(rgb), face is not None))
                while store and store[0][0] < now - WINDOW:
                    store.popleft()

            # the picture the participant sees: mirrored, with the face landmarks
            view = cv2.flip(frame, 1)
            if face is not None:
                colour = (120, 200, 90) if ec else (60, 180, 240)
                vh, vw = view.shape[:2]
                for x, y in zip(face["xs"][::3], face["ys"][::3]):
                    cv2.circle(view, (int((1 - x) * vw), int(y * vh)), 2, colour, -1, cv2.LINE_AA)
            okj, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])

            with self.lock:
                s = self.session
                if s["active"]:
                    s["frame_cues"]["eye"].append(ec); s["frame_cues"]["smile"].append(sm)
                    if li is not None:
                        s["frame_cues"]["light"].append(li)
                # results from the scorer
                try:
                    while True:
                        msg = self.res_q.get_nowait()
                        if msg.get("ready"):
                            self.state["ready"] = True
                        else:
                            res, prosody = msg["result"], msg["prosody"]
                            self.state.update(result=res, busy=False, latency=msg["seconds"])
                            if s["active"]:
                                s["updates"].append({"t": msg["t"],
                                                     **{k + "_pct": v["percentile"] for k, v in res.items()},
                                                     **{k: cues[k] for k in ("eye", "smile", "light")}})
                                s["prosody"].append(prosody)
                                small = cv2.resize(view, (640, int(640 * view.shape[0] / view.shape[1])))
                                s["snaps"].append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
                except queue.Empty:
                    pass
                self.state.update(cues=cues, face=face is not None,
                                  tips=tips_from(cues, prosody) if self.state["result"] else [])
                busy = self.state["busy"]
                ready = self.state["ready"]

            span = store[-1][0] - store[0][0] if len(store) > 1 else 0
            if ready and not busy and now - last_send >= UPDATE_EVERY and span >= 5:
                items = list(store)
                fi = np.linspace(0, len(items) - 1, N_FACE).astype(int)
                si = np.linspace(0, len(items) - 1, N_SCENE).astype(int)
                job = {"faces": [items[i][1] for i in fi], "scenes": [items[i][2] for i in si],
                       "audio": self.audio.last(span), "t": now}
                try:
                    self.req_q.put_nowait(job)
                    with self.lock:
                        self.state["busy"] = True
                    last_send = now
                except queue.Full:
                    pass

            if okj:
                with self.frame_cv:
                    self.jpeg = jpg.tobytes()
                    self.frame_cv.notify_all()

    def snapshot(self):
        with self.lock:
            st = dict(self.state)
            s = self.session
            st["session"] = {"active": s["active"],
                             "elapsed": time.time() - s["t0"] if s["active"] and s["t0"] else 0,
                             "updates": len(s["updates"]),
                             "timeline": [u["interview_pct"] for u in s["updates"]],
                             "name": (s["participant"] or {}).get("name", "")}
        return st

    def close(self):
        self.running = False
        try:
            self.req_q.put("stop", timeout=1)
        except Exception:
            pass
        self.cap.release(); self.audio.close()


def make_app(engine):
    from flask import Flask, Response, jsonify, request, send_from_directory

    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<path:p>")
    def static_files(p):
        return send_from_directory(STATIC, p)

    @app.get("/video")
    def video():
        def gen():
            last = None
            while engine.running:
                with engine.frame_cv:
                    engine.frame_cv.wait(timeout=1)
                    j = engine.jpeg
                if j is None or j is last:
                    continue
                last = j
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

    @app.get("/api/state")
    def state():
        return jsonify(engine.snapshot())

    @app.post("/api/start")
    def start():
        p = request.get_json(force=True) or {}
        engine.start_session({"name": (p.get("name") or "").strip()[:60], "cc": p.get("cc", "970"),
                              "phone": p.get("phone", ""), "consent": bool(p.get("consent"))})
        return jsonify(ok=True)

    @app.post("/api/stop")
    def stop():
        out, err = engine.stop_session()
        if err:
            return jsonify(ok=False, error=err)
        return jsonify(ok=True, **out)

    @app.get("/api/report/<rid>.png")
    def report_png(rid):
        e = engine.reports.get(rid)
        if not e:
            return "not found", 404
        dl = request.args.get("download")
        headers = {"Content-Disposition": f'attachment; filename="interview_report_{rid}.png"'} if dl else {}
        return Response(e["png"], mimetype="image/png", headers=headers)

    @app.post("/api/clipboard/<rid>")
    def clipboard(rid):
        ok, msg = engine.copy_to_clipboard(rid)
        return jsonify(ok=ok, error=msg)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fake", action="store_true", help="random models (testing the page only)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    engine = Engine(args)
    atexit.register(engine.close)
    app = make_app(engine)
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nInterview Coach is running: {url}   (Ctrl+C to stop)\n")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
