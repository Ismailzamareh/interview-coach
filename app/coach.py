"""Interview Coach — turn one practice session into indicators, an analysis and recommendations.

Pure functions (no camera, no models), so the logic can be tested and read on its own.

The thresholds are the ones the live demo already used:
    * eye contact, smile and light: cues that separated high and low scorers in the dataset
      (the paper: the "well lit" probe correlated with the interview label as strongly as
      "looking at the camera", r = 0.39 and 0.38);
    * voice: eGeMAPS measures compared with the median of the top and bottom quarter of the dataset.
The scores are what strangers would probably think of a 15-second clip. They are not a hiring decision.
"""
import numpy as np

# ---------------------------------------------------------------- thresholds (same as app/live_demo.py)
EYE_OK, EYE_GOOD = 0.60, 0.75          # share of frames looking at the camera
SMILE_OK, SMILE_GOOD = 0.08, 0.18      # MediaPipe smile blendshape, mean of both sides (one moment)
SMILE_TIME_OK, SMILE_TIME_GOOD = 0.10, 0.25   # share of the answer with a visible smile
LIGHT_OK, LIGHT_GOOD, LIGHT_HIGH = 85, 110, 215   # mean grey level of the face (0-255)

GOOD, OK, WORK = "good", "ok", "work"

LABELS = {
    "eye": ("Eye contact", "التواصل البصري"),
    "light": ("Light on the face", "الإضاءة على الوجه"),
    "smile": ("Smile", "الابتسامة"),
    "loudness": ("Voice loudness", "علوّ الصوت"),
    "pitch_variation": ("Tone variation", "تنويع نبرة الصوت"),
    "syllable_rate": ("Speaking pace", "سرعة الكلام"),
    "pause_length": ("Pauses", "التوقفات"),
}

ADVICE = {
    "eye": {
        "en": ["Look at the camera lens, not at your own picture on the screen.",
               "Put the video window just under the camera so your eyes stay close to it."],
        "ar": ["انظر إلى عدسة الكاميرا لا إلى صورتك على الشاشة.",
               "ضع نافذة الفيديو تحت الكاميرا مباشرة حتى تبقى عيناك قريبتين منها."],
    },
    "light": {
        "en": ["Sit facing a window or a lamp so the light falls on your face.",
               "Avoid a bright window or lamp behind you."],
        "ar": ["اجلس مقابل نافذة أو مصباح حتى يقع الضوء على وجهك.",
               "تجنّب وجود نافذة أو مصباح قوي خلفك."],
    },
    "light_high": {
        "en": ["The face is over-lit: move the lamp a little further away or use softer light."],
        "ar": ["الإضاءة على وجهك قوية جداً: أبعد المصباح قليلاً أو استخدم ضوءاً أنعم."],
    },
    "smile": {
        "en": ["Start and finish your answer with a light, natural smile.",
               "Smile when you greet and when you say your name."],
        "ar": ["ابدأ إجابتك واختمها بابتسامة خفيفة وطبيعية.",
               "ابتسم عند التحية وعند ذكر اسمك."],
    },
    "loudness": {
        "en": ["Speak a little louder, as if the listener sits two metres away.",
               "Keep the microphone at a steady distance."],
        "ar": ["ارفع صوتك قليلاً كأن المستمع يجلس على بعد مترين.",
               "حافظ على مسافة ثابتة من الميكروفون."],
    },
    "pitch_variation": {
        "en": ["Stress the key word in each sentence; a flat tone sounds less engaged.",
               "Read one answer aloud twice, the second time with more expression."],
        "ar": ["شدّد على الكلمة المهمة في كل جملة؛ النبرة الرتيبة تبدو أقل حماساً.",
               "اقرأ إجابة واحدة بصوت عالٍ مرتين، والثانية بتعبير أكبر."],
    },
    "syllable_rate": {
        "en": ["Keep a steady, comfortable pace; pause briefly between ideas instead of rushing."],
        "ar": ["حافظ على سرعة كلام مريحة وثابتة، وتوقف قليلاً بين الأفكار بدل الاستعجال."],
    },
    "pause_length": {
        "en": ["Shorten long silences: prepare the first sentence of each answer in advance."],
        "ar": ["قصّر فترات الصمت الطويلة: جهّز الجملة الأولى من كل إجابة مسبقاً."],
    },
}

SPEECH_MIN = 0.25        # share of 1-second windows in which the jaw moved; below this nobody really spoke
AUDIO_MIN_DB = -55.0     # whole-recording level; below this the microphone picked up (almost) nothing

ADVICE["speak"] = {
    "en": ["Answer the question aloud, as in a real interview, for 30-60 seconds.",
           "Check that the right microphone is selected and not muted."],
    "ar": ["أجب عن السؤال بصوت مسموع كما في مقابلة حقيقية، لمدة 30-60 ثانية.",
           "تأكد من اختيار الميكروفون الصحيح وأنه غير مكتوم."],
}
LABELS["speak"] = ("Speak your answer", "تحدّث بإجابتك")
MULTI_MAX = 0.15         # another face in more than 15 % of the frames -> results may describe the wrong person
PITCH_HIGH = 15.0        # median head tilt to the camera above this -> the camera is not at eye level
ADVICE["alone"] = {
    "en": ["Do the test alone in the frame: the system follows one face, and other faces change the scene and the score."],
    "ar": ["أجرِ الاختبار وحدك أمام الكاميرا: النظام يتابع وجهاً واحداً، ووجود وجوه أخرى يغيّر المشهد والنتيجة."],
}
ADVICE["camera"] = {
    "en": ["Raise the camera to eye level (put the laptop on books, or the phone on a stand).",
           "Sit about an arm's length away so your head and shoulders fill the picture."],
    "ar": ["ارفع الكاميرا إلى مستوى عينيك (ضع اللابتوب على كتب، أو الهاتف على حامل).",
           "اجلس على بعد طول ذراع تقريباً حتى يظهر رأسك وكتفاك في الصورة."],
}
LABELS["alone"] = ("Be alone in the frame", "كن وحدك أمام الكاميرا")
LABELS["camera"] = ("Camera at eye level", "الكاميرا بمستوى العينين")

# order of importance in the report (light and eye contact first: the strongest cues in the dataset)
ORDER = ["light", "eye", "loudness", "pitch_variation", "syllable_rate", "pause_length", "smile"]


def _status(v, ok, good):
    return GOOD if v >= good else (OK if v >= ok else WORK)


def visual_indicators(eye, smile, light):
    """Eye contact, smile and light -> list of indicator dicts."""
    out = []
    out.append({"key": "eye", "value": eye, "shown": f"{eye * 100:.0f}%", "target": f"{EYE_OK * 100:.0f}%+",
                "status": _status(eye, EYE_OK, EYE_GOOD),
                "why_en": f"You looked at the camera {eye * 100:.0f}% of the time.",
                "why_ar": f"نظرت إلى الكاميرا {eye * 100:.0f}% من الوقت."})
    st = _status(light, LIGHT_OK, LIGHT_GOOD)
    if light > LIGHT_HIGH:
        st = OK
    out.append({"key": "light", "value": light, "shown": f"{light:.0f}/255", "target": f"{LIGHT_OK}+",
                "status": st, "high": light > LIGHT_HIGH,
                "why_en": f"Average brightness of your face: {light:.0f} of 255.",
                "why_ar": f"متوسط إضاءة وجهك: {light:.0f} من 255."})
    out.append({"key": "smile", "value": smile, "shown": f"{smile * 100:.0f}%",
                "target": f"{SMILE_TIME_OK * 100:.0f}%+",
                "status": _status(smile, SMILE_TIME_OK, SMILE_TIME_GOOD),
                "why_en": f"You smiled visibly in {smile * 100:.0f}% of your answer.",
                "why_ar": f"ظهرت ابتسامتك بوضوح في {smile * 100:.0f}% من وقت إجابتك."})
    return out


def voice_indicators(prosody):
    """prosody: key -> {you, top25, bottom25} (eGeMAPS). Compared with the dataset's top and bottom quarter."""
    out = []
    for key in ["loudness", "pitch_variation", "syllable_rate", "pause_length"]:
        p = prosody.get(key)
        if not p:
            continue
        top, bot, you = p["top25"], p["bottom25"], p["you"]
        if abs(top - bot) <= 0.05 * (abs(top) + 1e-6):         # does not separate high and low scorers
            continue
        good_is_high = top > bot
        mid = (top + bot) / 2
        if good_is_high:
            status = GOOD if you >= top else (OK if you >= mid else WORK)
        else:
            status = GOOD if you <= top else (OK if you <= mid else WORK)
        side_en = "higher" if good_is_high else "lower"
        side_ar = "الأعلى" if good_is_high else "الأقل"
        out.append({"key": key, "value": you, "shown": f"{you:.2f}", "target": f"{top:.2f}",
                    "status": status,
                    "why_en": f"Yours: {you:.2f}. Speakers rated in the top quarter: {top:.2f}, "
                              f"bottom quarter: {bot:.2f} ({side_en} is better here).",
                    "why_ar": f"قيمتك: {you:.2f}. المتحدثون في الربع الأعلى: {top:.2f}، "
                              f"وفي الربع الأدنى: {bot:.2f} (القيمة {side_ar} أفضل هنا)."})
    return out


def moment_issues(cues):
    """Which visual cues were weak at one moment (for the annotated photo)."""
    issues = []
    if cues.get("eye", 1) < EYE_OK:
        issues.append(("Not looking at the camera", "لا تنظر إلى الكاميرا"))
    if cues.get("light", 255) < LIGHT_OK:
        issues.append(("Face too dark", "الوجه معتم"))
    elif cues.get("light", 0) > LIGHT_HIGH:
        issues.append(("Face over-lit", "إضاءة زائدة على الوجه"))
    if cues.get("smile", 1) < SMILE_OK:
        issues.append(("No smile", "بلا ابتسامة"))
    return issues


def moment_strengths(cues):
    good = []
    if cues.get("eye", 0) >= EYE_GOOD:
        good.append(("Eye contact", "تواصل بصري"))
    if LIGHT_GOOD <= cues.get("light", 0) <= LIGHT_HIGH:
        good.append(("Good light", "إضاءة جيدة"))
    if cues.get("smile", 0) >= SMILE_GOOD:
        good.append(("Smile", "ابتسامة"))
    return good


def band(pct):
    """Plain-language band for a percentile."""
    if pct >= 75:
        return "Strong first impression", "انطباع أول قوي"
    if pct >= 50:
        return "Above average", "أعلى من المتوسط"
    if pct >= 25:
        return "Below average", "أقل من المتوسط"
    return "Needs practice", "يحتاج إلى تدريب"


def analyse(updates, frame_cues, prosody_list, speech=None, segments=None, frames=None):
    """updates: one dict per model update during the session
         {t, interview_pct, neuroticism_pct, extraversion_pct, eye, smile, light, snap}
       frame_cues: per-frame lists {eye: [...], smile: [...], light: [...]}
       prosody_list: list of prosody dicts (one per update) from the scorer
    Returns the whole report as a dict (also what the browser shows)."""
    if not updates:
        return None
    pct = np.array([u["interview_pct"] for u in updates])
    calm = float(np.mean([u["neuroticism_pct"] for u in updates]))
    energy = float(np.mean([u["extraversion_pct"] for u in updates]))
    eye = float(np.mean(frame_cues["eye"])) if frame_cues["eye"] else 0.0
    smile = (speech or {}).get("smile_time")
    if smile is None:
        smile = float(np.mean(np.array(frame_cues["smile"]) > 0.15)) if frame_cues["smile"] else 0.0
    light = float(np.mean(frame_cues["light"])) if frame_cues["light"] else 0.0

    prosody = {}
    for key in ["loudness", "pitch_variation", "syllable_rate", "pause_length"]:
        vals = [p[key] for p in prosody_list if p and key in p]
        if vals:
            prosody[key] = {"you": float(np.mean([v["you"] for v in vals])),
                            "top25": vals[0]["top25"], "bottom25": vals[0]["bottom25"]}

    speech = speech or {}
    mouth = speech.get("mouth_active", speech.get("mouth_ratio", 1.0))
    no_speech = mouth < SPEECH_MIN or speech.get("audio_db", 0.0) < AUDIO_MIN_DB
    # without speech the voice measures describe room noise, not the participant: leave them out
    indicators = visual_indicators(eye, smile, light) + ([] if no_speech else voice_indicators(prosody))
    by_key = {i["key"]: i for i in indicators}

    recs = []
    multi = speech.get("multi_faces", 0.0)
    if multi > MULTI_MAX:
        recs.append({"key": "alone", "title_en": LABELS["alone"][0], "title_ar": LABELS["alone"][1], "status": WORK,
                     "why_en": f"Another face was in the picture in {multi * 100:.0f}% of the session, so the results may be mixed.",
                     "why_ar": f"ظهر وجه آخر في الصورة في {multi * 100:.0f}% من الجلسة، لذلك قد تختلط النتائج.",
                     "how_en": ADVICE["alone"]["en"], "how_ar": ADVICE["alone"]["ar"]})
    pitch = speech.get("pitch_median", 0.0)
    if pitch > PITCH_HIGH and eye < EYE_GOOD:
        recs.append({"key": "camera", "title_en": LABELS["camera"][0], "title_ar": LABELS["camera"][1], "status": WORK,
                     "why_en": f"Your head was tilted about {pitch:.0f}° away from the camera on average, so the camera "
                               "is probably below or above your eyes and eye contact cannot be counted.",
                     "why_ar": f"كان رأسك مائلاً عن الكاميرا بحوالي {pitch:.0f}° في المتوسط، فالكاميرا غالباً أسفل "
                               "عينيك أو أعلى منهما، ولا يُحتسب التواصل البصري.",
                     "how_en": ADVICE["camera"]["en"], "how_ar": ADVICE["camera"]["ar"]})
    if no_speech:
        recs.append({"key": "speak", "title_en": LABELS["speak"][0], "title_ar": LABELS["speak"][1], "status": WORK,
                     "why_en": f"Your mouth moved in only {mouth * 100:.0f}% of the recording, so no answer was heard. "
                               "The voice measures were not used and the score is not meaningful.",
                     "why_ar": f"تحرّك فمك في {mouth * 100:.0f}% فقط من التسجيل، فلم تُسمع إجابة. "
                               "لم تُستخدم مقاييس الصوت، والنتيجة غير معبّرة.",
                     "how_en": ADVICE["speak"]["en"], "how_ar": ADVICE["speak"]["ar"]})
    for key in ORDER:
        ind = by_key.get(key)
        if not ind or ind["status"] == GOOD:
            continue
        adv = ADVICE["light_high"] if key == "light" and ind.get("high") else ADVICE[key]
        recs.append({"key": key, "title_en": LABELS[key][0], "title_ar": LABELS[key][1],
                     "status": ind["status"], "why_en": ind["why_en"], "why_ar": ind["why_ar"],
                     "how_en": adv["en"], "how_ar": adv["ar"]})
    first = {"alone": 0, "speak": 1, "camera": 2}
    recs.sort(key=lambda r: (first.get(r["key"], 3), 0 if r["status"] == WORK else 1))   # set-up problems first, then weakest
    strengths = [{"key": i["key"], "en": LABELS[i["key"]][0], "ar": LABELS[i["key"]][1]}
                 for i in indicators if i["status"] == GOOD]

    worst = int(np.argmin(pct))
    best = int(np.argmax(pct))
    mean_pct = float(pct.mean())
    b_en, b_ar = band(mean_pct)
    questions = per_question(segments, frames, updates, prosody_list,
                             audio_ok=(speech.get("audio_db", 0.0) >= AUDIO_MIN_DB)) if segments and frames else []
    scored = [q for q in questions if q["pct"] is not None]
    best_q = max(scored, key=lambda q: q["pct"])["n"] if len(scored) >= 2 else None
    worst_q = min(scored, key=lambda q: q["pct"])["n"] if len(scored) >= 2 else None
    return {
        "questions": questions, "best_q": best_q, "worst_q": worst_q, "t0": float(updates[0]["t"]),
        "n_updates": len(updates), "no_speech": no_speech, "multi_faces": multi, "mouth_active": mouth, "speech_stats": speech,
        "duration": float(updates[-1]["t"] - updates[0]["t"] + 15.0),
        "interview_pct": mean_pct, "interview_min": float(pct.min()), "interview_max": float(pct.max()),
        "band_en": b_en, "band_ar": b_ar,
        "calm_pct": calm, "energy_pct": energy,
        "timeline": [{"t": float(u["t"] - updates[0]["t"]), "pct": float(u["interview_pct"])} for u in updates],
        "indicators": [{**i, "label_en": LABELS[i["key"]][0], "label_ar": LABELS[i["key"]][1]} for i in indicators],
        "strengths": strengths,
        "recommendations": recs[:4],
        "worst": {"i": worst, "t": float(updates[worst]["t"] - updates[0]["t"]), "pct": float(pct[worst]),
                  "issues": moment_issues(updates[worst])},
        "best": {"i": best, "t": float(updates[best]["t"] - updates[0]["t"]), "pct": float(pct[best]),
                 "good": moment_strengths(updates[best])},
    }


def whatsapp_text(name, report, lang="ar"):
    """The message that goes with the report picture, in the participant's language."""
    r, ar = report, lang == "ar"
    L = []
    if ar:
        L += [f"مرحباً {name}", "نتيجة تدريبك على المقابلة — مدرّب المقابلات", "",
              f"• انطباع المقابلة: أعلى من {r['interview_pct']:.0f}% من مقاطع البيانات ({r['band_ar']})"]
        if r.get("no_speech"):
            L.append("تنبيه: لم نسمع إجابة في التسجيل، لذلك النتيجة غير معبّرة. أعد الاختبار وأنت تتحدث.")
        L += [f"• الهدوء: {r['calm_pct']:.0f}%   • الحيوية: {r['energy_pct']:.0f}%", ""]
        if r["strengths"]:
            L.append("نقاط قوتك: " + "، ".join(s["ar"] for s in r["strengths"]))
        if r.get("questions") and len(r["questions"]) > 1:
            L.append("حسب السؤال:")
            for q in r["questions"]:
                sc = f"{q['pct']:.0f}%" if q["pct"] is not None else "إجابة قصيرة"
                fo = ("، ركّز على: " + "، ".join(f["ar"] for f in q["focus"])) if q["focus"] else ""
                L.append(f"س{q['n']} ({q['q_ar']}): {sc}{fo}")
            L.append("")
        if r["recommendations"]:
            L.append("ما تحسّنه:")
            for k, rec in enumerate(r["recommendations"], 1):
                L.append(f"{k}) {rec['title_ar']}: {rec['how_ar'][0]}")
        L += ["", "التقرير الكامل مع صورتك في الصورة المرفقة.",
              "هذه تقديرات لانطباع المشاهدين عن مقطع قصير، وليست قراراً للتوظيف."]
    else:
        L += [f"Hi {name},", "Your interview practice result — Interview Coach", "",
              f"• Interview impression: higher than {r['interview_pct']:.0f}% of the dataset clips ({r['band_en']})"]
        if r.get("no_speech"):
            L.append("Note: no answer was heard in the recording, so the score is not meaningful. Please try again speaking aloud.")
        L += [f"• Calm: {r['calm_pct']:.0f}%   • Energy: {r['energy_pct']:.0f}%", ""]
        if r["strengths"]:
            L.append("Your strengths: " + ", ".join(s["en"] for s in r["strengths"]))
        if r.get("questions") and len(r["questions"]) > 1:
            L.append("By question:")
            for q in r["questions"]:
                sc = f"{q['pct']:.0f}%" if q["pct"] is not None else "short answer"
                fo = (", focus on: " + ", ".join(f["en"] for f in q["focus"])) if q["focus"] else ""
                L.append(f"Q{q['n']} ({q['q_en']}): {sc}{fo}")
            L.append("")
        if r["recommendations"]:
            L.append("To improve:")
            for k, rec in enumerate(r["recommendations"], 1):
                L.append(f"{k}) {rec['title_en']}: {rec['how_en'][0]}")
        L += ["", "The full report with your photo is in the attached picture.",
              "These are estimates of how viewers perceive a short clip, not a hiring decision."]
    return "\n".join(L)

# ---------------------------------------------------------------- one result per question
WINDOW_S = 15.0           # the model looks at the last 15 s
OWN_SHARE = 0.6           # a model update belongs to a question if 60 % of its window lies inside that answer
SHORT_S = 12.0            # shorter answers get indicators but no model score


def _windows_active(jaws, fps=15):
    wins = [jaws[k:k + fps] for k in range(0, max(1, len(jaws) - fps + 1), fps)]
    act = [max(w) - min(w) > 0.025 for w in wins if len(w)]
    return float(np.mean(act)) if act else 0.0


def per_question(segments, frames, updates, prosody_list, audio_ok=True):
    """segments: [{q_en, q_ar, start, end}] in seconds from the start of the recording.
    frames: (t, eye, smile, light|None, jaw, counted) per frame. Returns one dict per answer."""
    out = []
    for k, sg in enumerate(segments):
        a, z = float(sg["start"]), float(sg["end"])
        fr = [f for f in frames if a <= f[0] < z]
        cnt = [f for f in fr if f[5]]
        eye = float(np.mean([f[1] for f in cnt])) if cnt else 0.0
        smile = float(np.mean([f[2] > 0.15 for f in cnt])) if cnt else 0.0
        lights = [f[3] for f in cnt if f[3] is not None]
        light = float(np.mean(lights)) if lights else 0.0
        mouth = _windows_active([f[4] for f in fr]) if fr else 0.0
        own = []
        for u, p in zip(updates, prosody_list):
            w0 = max(0.0, u["t"] - WINDOW_S)
            span = max(u["t"] - w0, 1e-6)
            inside = max(0.0, min(u["t"], z) - max(w0, a))
            if inside / span >= OWN_SHARE:
                own.append((u, p))
        dur = z - a
        pct = float(np.mean([u["interview_pct"] for u, _ in own])) if own and dur >= SHORT_S else None
        no_speech = mouth < SPEECH_MIN or not audio_ok
        prosody = {}
        if not no_speech:
            for key in ["loudness", "pitch_variation", "syllable_rate", "pause_length"]:
                vals = [p[key] for _, p in own if p and key in p]
                if vals:
                    prosody[key] = {"you": float(np.mean([v["you"] for v in vals])),
                                    "top25": vals[0]["top25"], "bottom25": vals[0]["bottom25"]}
        if dur < 5 or len(cnt) < 15:          # skipped almost at once: nothing to judge
            out.append({"n": k + 1, "q_en": sg.get("q_en", ""), "q_ar": sg.get("q_ar", ""), "start": a, "end": z,
                        "duration": dur, "pct": None, "short": True, "skipped": True, "no_speech": False,
                        "mouth_active": mouth, "indicators": [], "focus": []})
            continue
        inds = visual_indicators(eye, smile, light) + voice_indicators(prosody)
        by = {i["key"]: i for i in inds}
        focus = []
        seen = [f[6] for f in fr if len(f) > 6 and f[6] >= 1]
        mq = float(np.mean([n >= 2 for n in seen])) if seen else 0.0
        if mq > MULTI_MAX:
            focus.append({"key": "alone", "en": "Another person in the picture", "ar": "شخص آخر في الصورة",
                          "why_en": f"in {mq * 100:.0f}% of this answer", "why_ar": f"في {mq * 100:.0f}% من هذه الإجابة"})
        if no_speech:
            focus.append({"key": "speak", "en": "No answer heard", "ar": "لم تُسمع إجابة",
                          "why_en": f"mouth moved in {mouth * 100:.0f}% of this answer",
                          "why_ar": f"تحرّك الفم في {mouth * 100:.0f}% من هذه الإجابة"})
        for key in ORDER:
            i = by.get(key)
            if i and i["status"] == WORK:
                focus.append({"key": key, "en": LABELS[key][0], "ar": LABELS[key][1],
                              "why_en": i["why_en"], "why_ar": i["why_ar"]})
        out.append({"n": k + 1, "q_en": sg.get("q_en", ""), "q_ar": sg.get("q_ar", ""),
                    "start": a, "end": z, "duration": dur, "pct": pct, "short": pct is None,
                    "no_speech": no_speech, "mouth_active": mouth,
                    "indicators": [{"key": i["key"], "label_en": LABELS[i["key"]][0], "label_ar": LABELS[i["key"]][1],
                                    "shown": i["shown"], "status": i["status"]} for i in inds],
                    "focus": focus[:2]})
    return out
