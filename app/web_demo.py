"""Interview Coach — web demo: record a practice answer in the browser, get a report.

Run from the project folder, inside the virtual environment:

    python -m app.web_demo                  # on your own Mac: http://127.0.0.1:8765  (WhatsApp sending on)
    python -m app.web_demo --public         # on a server behind HTTPS: download only, no WhatsApp

How it works
    1. The participant enters name and phone (both required) and ticks the consent box.
    2. Start: full screen, camera on, countdown 3-2-1, a practice question, then the browser records
       (20 s minimum, 90 s maximum). The camera is off before Start and after Finish.
    3. The recording is analysed here with the same pipeline as the live demo (app/analyze_video.py)
       and app/coach.py turns it into indicators, an analysis and recommendations.
    4. The report (picture or PDF) can be downloaded. On your own Mac (not --public) it can also be
       sent on WhatsApp: a wa.me chat opens with the message and the picture is copied to the clipboard.

Privacy: the recording is deleted after the analysis. Local mode keeps the report and two photos in
app/sessions/ (git-ignored). Public mode keeps only name, phone, date and score in
app/sessions/participants.csv, and the report in memory for one hour.
"""
import argparse
import atexit
import csv
import io
import json
import multiprocessing as mp
import platform
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.live_demo import FaceAnalyser, MODELS_PATH
from app import coach, report_card
from app.analyze_video import analyse_recording

STATIC = Path(__file__).resolve().parent / "static"
SESSIONS = ROOT / "app" / "sessions"
MAX_UPLOAD_MB = 150
KEEP_PUBLIC_REPORTS = 3600          # seconds


def wa_number(cc, phone):
    """Country code + local number -> digits for wa.me (e.g. 970 + 0599123456 -> 970599123456)."""
    cc = re.sub(r"\D", "", cc or "")
    ph = re.sub(r"\D", "", phone or "")
    if ph.startswith("00"):
        ph = ph[2:]
    if cc and ph.startswith(cc):
        return ph
    return cc + ph.lstrip("0")


class Service:
    def __init__(self, args):
        self.args = args
        self.public = args.public
        ctx = mp.get_context("spawn")
        self.req_q, self.res_q = ctx.Queue(maxsize=1), ctx.Queue()
        from app.scorer import scorer_main
        self.worker = ctx.Process(target=scorer_main, args=(self.req_q, self.res_q, str(MODELS_PATH), args.fake),
                                  daemon=True)
        self.worker.start()
        self.ready = False
        threading.Thread(target=self._wait_ready, daemon=True).start()
        from src.icoach.multimodal import letterbox
        self.letterbox = letterbox
        self.face_an = FaceAnalyser(fake=args.fake)
        self.run_lock = threading.Lock()         # one analysis at a time (MediaPipe and the scorer are shared)
        self.jobs, self.reports = {}, {}
        import numpy as np
        z = np.load(MODELS_PATH, allow_pickle=True)              # the stacking layer, shown while analysing
        self.model_info = {"names": [str(n) for n in z["names"]],
                           "weights": [float(w) for w in z["interview__stack_coef"]],
                           "intercept": float(z["interview__stack_intercept"])}

    def _wait_ready(self):
        msg = self.res_q.get()
        if msg.get("ready"):
            self.ready = True

    def score_window(self, job):
        self.req_q.put(job)
        while True:
            msg = self.res_q.get()
            if "result" in msg:
                return msg["result"], msg["prosody"]
            if msg.get("ready"):
                self.ready = True

    # ------------------------------------------------------------ one participant
    def submit(self, path, participant):
        jid = uuid.uuid4().hex[:12]
        self.jobs[jid] = {"progress": 0.0, "state": "queued", "error": None, "result": None}
        threading.Thread(target=self._run, args=(jid, path, participant), daemon=True).start()
        return jid

    def _run(self, jid, path, p):
        job = self.jobs[jid]
        try:
            with self.run_lock:
                job["state"] = "analysing"
                count = [0]

                def scored(window):                             # keeps the latest window for the animation
                    res, pros = self.score_window(window)
                    count[0] += 1
                    r = res["interview"]
                    job["live"] = {"n": count[0], "t": float(window["t"]), "parts": r["parts"],
                                   "score": r["score"], "pct": r["percentile"]}
                    return res, pros

                rec = analyse_recording(path, self.face_an, self.letterbox, scored,
                                        progress=lambda f: job.__setitem__("progress", f),
                                        ignore=p.get("ignore", ()))
            if len(rec["updates"]) < 2:
                raise ValueError("Recording too short: speak for at least 20 seconds. / تحدّث 20 ثانية على الأقل.")
            report = coach.analyse(rec["updates"], rec["frame_cues"], rec["prosody"], rec.get("speech"),
                                   segments=p.get("segments"), frames=rec.get("frames"))
            from PIL import Image
            worst_img = Image.open(io.BytesIO(rec["snaps"][report["worst"]["i"]]))
            best_img = Image.open(io.BytesIO(rec["snaps"][report["best"]["i"]]))
            lang = p.get("lang", "ar")
            card = report_card.build(report, p["name"], worst_img, best_img, lang=lang)
            png, pdf = report_card.to_png_bytes(card), report_card.to_pdf_bytes(card)
            number = wa_number(p["cc"], p["phone"])
            text = coach.whatsapp_text(p["name"], report, lang)
            rid = time.strftime("%Y%m%d_%H%M%S_") + jid[:4]
            entry = {"png": png, "pdf": pdf, "dir": None, "t": time.time(), "name": p["name"]}
            SESSIONS.mkdir(parents=True, exist_ok=True)
            if self.public:
                new = not (SESSIONS / "participants.csv").exists()
                with open(SESSIONS / "participants.csv", "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["date", "name", "phone", "interview_percentile"])
                    w.writerow([time.strftime("%Y-%m-%d %H:%M"), p["name"], number, f"{report['interview_pct']:.0f}"])
            else:
                d = SESSIONS / (rid + "_" + re.sub(r"[^\w\-]+", "_", p["name"])[:40])
                d.mkdir(parents=True, exist_ok=True)
                (d / "report.png").write_bytes(png); (d / "report.pdf").write_bytes(pdf)
                (d / "message.txt").write_text(text, encoding="utf-8")
                json.dump({"participant": {"name": p["name"], "phone": number}, "report": report},
                          open(d / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                worst_img.save(d / "weakest_moment.jpg"); best_img.save(d / "best_moment.jpg")
                entry["dir"] = d
            self.reports[rid] = entry
            out = {"id": rid, "report": report, "saved": str(entry["dir"] or "")}
            if not self.public:
                q = urllib.parse.quote(text)
                out["links"] = {"wa_me": f"https://wa.me/{number}?text={q}",
                                "web": f"https://web.whatsapp.com/send?phone={number}&text={q}"}
            job.update(result=out, state="done", progress=1.0)
        except Exception as e:                                    # shown to the participant
            job.update(state="error", error=str(e))
        finally:
            Path(path).unlink(missing_ok=True)                    # the recording is never kept
            self._cleanup()

    def _cleanup(self):
        if not self.public:
            return
        old = [k for k, v in self.reports.items() if time.time() - v["t"] > KEEP_PUBLIC_REPORTS]
        for k in old:
            self.reports.pop(k, None)

    def copy_to_clipboard(self, rid):
        """Put the report picture on the macOS clipboard, ready for Cmd+V in WhatsApp (local mode only)."""
        e = self.reports.get(rid)
        if self.public or not e or not e["dir"]:
            return False, "not available"
        if platform.system() != "Darwin":
            return False, "clipboard copy works on macOS only; use Download"
        script = f'set the clipboard to (read (POSIX file "{e["dir"] / "report.png"}") as «class PNGf»)'
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        return r.returncode == 0, r.stderr.strip()

    def close(self):
        try:
            self.req_q.put("stop", timeout=1)
        except Exception:
            pass


def make_app(svc):
    from flask import Flask, Response, jsonify, request, send_from_directory

    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<path:p>")
    def static_files(p):
        return send_from_directory(STATIC, p)

    @app.get("/api/status")
    def status():
        busy = sum(1 for j in svc.jobs.values() if j["state"] in ("queued", "analysing"))
        return jsonify(ready=svc.ready, public=svc.public, whatsapp=not svc.public, queue=busy)

    @app.get("/api/model")
    def model():
        return jsonify(svc.model_info)

    @app.post("/api/analyse")
    def analyse():
        f = request.files.get("video")
        name = (request.form.get("name") or "").strip()[:60]
        phone = (request.form.get("phone") or "").strip()
        cc = request.form.get("cc") or "970"
        if not f or not name or len(re.sub(r"\D", "", phone)) < 7 or request.form.get("consent") != "1":
            return jsonify(ok=False, error="Name, phone number and consent are required. / الاسم ورقم الهاتف والموافقة مطلوبة."), 400
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".rec")
        f.save(tmp.name)
        try:
            ignore = [(float(a), float(b)) for a, b in json.loads(request.form.get("ignore") or "[]")][:50]
        except (ValueError, TypeError):
            ignore = []
        try:
            segments = [{"q_en": str(g.get("q_en", ""))[:200], "q_ar": str(g.get("q_ar", ""))[:200],
                         "start": float(g["start"]), "end": float(g["end"])}
                        for g in json.loads(request.form.get("segments") or "[]")][:10]
        except (ValueError, TypeError, KeyError):
            segments = []
        lang = "en" if request.form.get("lang") == "en" else "ar"
        jid = svc.submit(tmp.name, {"name": name, "phone": phone, "cc": cc, "ignore": ignore, "segments": segments,
                                    "lang": lang})
        return jsonify(ok=True, job=jid)

    @app.get("/api/job/<jid>")
    def job(jid):
        j = svc.jobs.get(jid)
        if not j:
            return jsonify(state="error", error="unknown job"), 404
        return jsonify(j)

    @app.get("/api/report/<rid>.<ext>")
    def report_file(rid, ext):
        e = svc.reports.get(rid)
        if not e or ext not in ("png", "pdf"):
            return "not found", 404
        mime = "image/png" if ext == "png" else "application/pdf"
        headers = {}
        if request.args.get("download"):
            headers["Content-Disposition"] = f'attachment; filename="interview_coach_report_{rid}.{ext}"'
        return Response(e[ext], mimetype=mime, headers=headers)

    @app.post("/api/clipboard/<rid>")
    def clipboard(rid):
        ok, msg = svc.copy_to_clipboard(rid)
        return jsonify(ok=ok, error=msg)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--public", action="store_true", help="server mode: download only, no WhatsApp, no photos kept")
    ap.add_argument("--fake", action="store_true", help="random models (testing the page only)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    svc = Service(args)
    atexit.register(svc.close)
    app = make_app(svc)
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nInterview Coach is running: {url}   (Ctrl+C to stop)\n")
    if not args.no_browser and not args.public:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
