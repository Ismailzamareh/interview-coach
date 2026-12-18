"""Interview Coach — the report picture that is sent to the participant (Arabic + English).

One tall image, made for a phone screen: score, indicators, the participant's own photo at the
weakest and the strongest moment, the timeline and the recommendations with their analysis.
"""
import io
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

NAVY = (23, 54, 80); BLUE = (46, 100, 180); GOLD = (201, 162, 39); INK = (30, 34, 40)
GREY = (90, 97, 109); LIGHT = (238, 242, 248); WHITE = (255, 255, 255)
GREEN = (46, 160, 90); AMBER = (230, 150, 30); RED = (210, 60, 60)
STATUS = {"good": (GREEN, "Good", "جيد"), "ok": (AMBER, "OK", "مقبول"), "work": (RED, "Improve", "يحتاج تحسين")}

W = 1080
PAD = 48

FONTS = Path(__file__).resolve().parent / "static" / "fonts"      # Tajawal (SIL Open Font License)
LATIN = [str(FONTS / "Tajawal-Medium.ttf"), "/System/Library/Fonts/Supplemental/Arial.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
LATIN_B = [str(FONTS / "Tajawal-Bold.ttf"), "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
ARABIC = [str(FONTS / "Tajawal-Medium.ttf"), "/System/Library/Fonts/SFArabic.ttf",
          "/System/Library/Fonts/Supplemental/GeezaPro.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
ARABIC_B = [str(FONTS / "Tajawal-Bold.ttf"), "/System/Library/Fonts/SFArabic.ttf",
            "/System/Library/Fonts/Supplemental/GeezaPro.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]

def _raqm_works():
    try:
        if not features.check("raqm"):
            return False
        ImageFont.truetype(str(Path(__file__).resolve().parent / "static" / "fonts" / "Tajawal-Regular.ttf"), 20,
                           layout_engine=ImageFont.Layout.RAQM).getbbox("مرحبا", direction="rtl", language="ar")
        return True
    except Exception:
        return False


RAQM = _raqm_works()
if not RAQM:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError:                       # last resort: letters unjoined, still readable as a list
        arabic_reshaper = None


def _first(paths):
    return next((p for p in paths if Path(p).exists()), None)


_FONTS = {}


def font(size, ar=False, bold=False):
    key = (size, ar, bold)
    if key not in _FONTS:
        path = _first((ARABIC_B if bold else ARABIC) if ar else (LATIN_B if bold else LATIN))
        try:
            eng = ImageFont.Layout.RAQM if RAQM else ImageFont.Layout.BASIC
            f = ImageFont.truetype(path, size, layout_engine=eng) if path else ImageFont.load_default()
            if ar and bold and path and "SFArabic" in path:
                try:
                    f.set_variation_by_name("Bold")
                except Exception:
                    pass
        except OSError:
            f = ImageFont.load_default()
        _FONTS[key] = f
    return _FONTS[key]


def _ar(text):
    if RAQM:
        return text, {"direction": "rtl", "language": "ar"}
    if arabic_reshaper:
        return get_display(arabic_reshaper.reshape(text)), {}
    return text, {}


def _has_ar(text):
    return any("\u0600" <= c <= "\u06ff" for c in text)


def _mixed(text):
    """Latin-first text that contains Arabic (a name, a bilingual label): bidi without forcing RTL."""
    if RAQM:
        return text, {}
    if arabic_reshaper:
        return get_display(arabic_reshaper.reshape(text)), {}
    return text, {}


def text_w(d, text, f, ar=False):
    if ar:
        t, kw = _ar(text)
        return d.textlength(t, font=f, **kw)
    if _has_ar(text):
        t, kw = _mixed(text)
        return d.textlength(t, font=f, **kw)
    return d.textlength(text, font=f)


def draw_text(d, xy, text, f, fill, ar=False, anchor=None):
    if ar:
        t, kw = _ar(text)
        d.text(xy, t, font=f, fill=fill, anchor=anchor or "ra", **kw)
    elif _has_ar(text):
        t, kw = _mixed(text)
        d.text(xy, t, font=f, fill=fill, anchor=anchor or "la", **kw)
    else:
        d.text(xy, text, font=f, fill=fill, anchor=anchor or "la")


def wrap(d, text, f, width, ar=False):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if text_w(d, t, f, ar) <= width or not cur:
            cur = t
        else:
            lines.append(cur); cur = w_
    if cur:
        lines.append(cur)
    return lines


def paragraph(d, x, y, text, f, fill, width, ar=False, gap=8):
    """Left-aligned English at x, or right-aligned Arabic ending at x + width. Returns the new y."""
    h = f.size + gap
    for line in wrap(d, text, f, width, ar):
        if ar:
            draw_text(d, (x + width, y), line, f, fill, ar=True)
        else:
            draw_text(d, (x, y), line, f, fill)
        y += h
    return y


def pill(d, x, y, text, f, bg, fg=WHITE, ar=False, right=False):
    tw = text_w(d, text, f, ar)
    w, h = tw + 28, f.size + 16
    x0 = x - w if right else x
    d.rounded_rectangle([x0, y, x0 + w, y + h], radius=h // 2, fill=bg)
    if ar:
        draw_text(d, (x0 + w - 14, y + 7), text, f, fg, ar=True)
    else:
        draw_text(d, (x0 + 14, y + 7), text, f, fg)
    return w, h


class Page:
    """Drawing helpers for one language: English left-to-right, Arabic right-to-left (mirrored layout)."""

    def __init__(self, d, lang):
        self.d, self.ar = d, (lang == "ar")

    def f(self, size, bold=False):
        return font(size, ar=self.ar, bold=bold)

    def x(self, off):                       # distance from the start side -> pixel x
        return W - PAD - off if self.ar else PAD + off

    def text(self, off, y, t, size, fill, bold=False, end=False):
        """At `off` from the start side (or from the end side if end=True)."""
        f = self.f(size, bold)
        if end:
            x = PAD + off if self.ar else W - PAD - off
            if self.ar:
                draw_text(self.d, (x, y), t, f, fill, ar=False, anchor="la") if not _has_ar(t) else \
                    self._ar_at(x, y, t, f, fill, "la")
            else:
                draw_text(self.d, (x, y), t, f, fill, anchor="ra")
        else:
            x = self.x(off)
            if self.ar:
                self._ar_at(x, y, t, f, fill, "ra")
            else:
                draw_text(self.d, (x, y), t, f, fill, anchor="la")

    def _ar_at(self, x, y, t, f, fill, anchor):
        tt, kw = _ar(t)
        self.d.text((x, y), tt, font=f, fill=fill, anchor=anchor, **kw)

    def para(self, off, y, t, size, fill, width, bold=False, gap=8):
        f = self.f(size, bold)
        h = f.size + gap
        for line in wrap(self.d, t, f, width, self.ar):
            if self.ar:
                self._ar_at(self.x(off), y, line, f, fill, "ra")
            else:
                draw_text(self.d, (self.x(off), y), line, f, fill)
            y += h
        return y

    def pill(self, off, y, t, size, bg, end=False, bold=True):
        f = self.f(size, bold)
        tw = text_w(self.d, t, f, self.ar)
        w, h = tw + 28, f.size + 16
        at_right = (self.ar and not end) or (not self.ar and end)
        x0 = (W - PAD - off - w) if at_right else (PAD + off)
        self.d.rounded_rectangle([x0, y, x0 + w, y + h], radius=h // 2, fill=bg)
        if self.ar:
            self._ar_at(x0 + w - 14, y + 7, t, f, WHITE, "ra")
        else:
            draw_text(self.d, (x0 + 14, y + 7), t, f, WHITE)
        return w, h


def annotate(img, labels, colour, title, lang):
    """The participant's photo with coloured labels for what happened at that moment."""
    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    ar = lang == "ar"
    d.rectangle([0, 0, img.width - 1, img.height - 1], outline=colour, width=8)
    y = 16
    f = font(24, ar=ar, bold=True)
    for en, a in labels[:3]:
        t = a if ar else en
        tw = text_w(d, t, f, ar)
        w, h = tw + 28, f.size + 16
        x0 = img.width - 16 - w if ar else 16
        d.rounded_rectangle([x0, y, x0 + w, y + h], radius=h // 2, fill=colour)
        if ar:
            tt, kw = _ar(t); d.text((x0 + w - 14, y + 7), tt, font=f, fill=WHITE, anchor="ra", **kw)
        else:
            d.text((x0 + 14, y + 7), t, font=f, fill=WHITE)
        y += h + 8
    band_h = 46
    d.rectangle([0, img.height - band_h, img.width, img.height], fill=(0, 0, 0))
    if ar:
        tt, kw = _ar(title); d.text((img.width - 16, img.height - band_h + 9), tt, font=font(24, ar=True, bold=True),
                                    fill=WHITE, anchor="ra", **kw)
    else:
        d.text((16, img.height - band_h + 11), title, font=font(24, bold=True), fill=WHITE)
    return img


def ring(d, cx, cy, r, pct, colour):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=LIGHT, width=26)
    d.arc([cx - r, cy - r, cx + r, cy + r], start=-90, end=-90 + 360 * pct / 100, fill=colour, width=26)


def build(report, name, worst_img=None, best_img=None, lang="ar"):
    """report: from app.coach.analyse. worst_img / best_img: PIL images of the participant (or None).
    lang: "ar" (right-to-left) or "en"."""
    R = report
    AR = lang == "ar"
    T = (lambda en, ar: ar) if AR else (lambda en, ar: en)
    img = Image.new("RGB", (W, 6000), WHITE)
    d = ImageDraw.Draw(img)
    P = Page(d, lang)
    inner = W - 2 * PAD

    # ---- header
    d.rectangle([0, 0, W, 230], fill=NAVY)
    P.text(0, 36, T("Interview Coach", "مدرّب المقابلات"), 54, WHITE, bold=True)
    P.text(0, 40, T("Practice report", "تقرير جلسة التدريب"), 28, (200, 210, 225), end=True)
    P.text(0, 120, name, 36, GOLD, bold=True)
    P.text(0, 172, time.strftime("%d-%m-%Y  %H:%M") + f"   ·   {R['duration']:.0f} " + T("s", "ث"), 26, (200, 210, 225))
    y = 270

    # ---- score: ring on the start side, text beside it
    col = GREEN if R["interview_pct"] >= 50 else (AMBER if R["interview_pct"] >= 25 else RED)
    cx = P.x(150)
    ring(d, cx, y + 150, 130, R["interview_pct"], col)
    draw_text(d, (cx, y + 135), f"{R['interview_pct']:.0f}%", font(64, bold=True), INK, anchor="mm")
    P._ar_at(cx, y + 190, "النسبة المئوية", font(22, ar=True), GREY, "mm") if AR else \
        draw_text(d, (cx, y + 190), "percentile", font(22), GREY, anchor="mm")
    off2 = 340
    P.text(off2, y + 14, T("Interview impression", "انطباع المقابلة"), 34, INK, bold=True)
    P.pill(off2, y + 74, T(R["band_en"], R["band_ar"]), 24, col)
    yy = y + 150
    bar_w = inner - off2
    for en, ar_, v, c in [("Calm", "الهدوء", R["calm_pct"], BLUE), ("Energy", "الحيوية", R["energy_pct"], GOLD)]:
        P.text(off2, yy, f"{T(en, ar_)}  {v:.0f}%", 24, INK, bold=True)
        if AR:
            x1 = W - PAD - off2; x0 = x1 - bar_w
            d.rounded_rectangle([x0, yy + 38, x1, yy + 54], radius=8, fill=LIGHT)
            d.rounded_rectangle([x1 - bar_w * v / 100, yy + 38, x1, yy + 54], radius=8, fill=c)
        else:
            x0 = PAD + off2
            d.rounded_rectangle([x0, yy + 38, x0 + bar_w, yy + 54], radius=8, fill=LIGHT)
            d.rounded_rectangle([x0, yy + 38, x0 + bar_w * v / 100, yy + 54], radius=8, fill=c)
        yy += 72
    y += 330
    if R.get("multi_faces", 0) > 0.15:
        d.rounded_rectangle([PAD, y, W - PAD, y + 76], radius=14, fill=(253, 244, 225))
        P.text(20, y + 20, T(f"Another face was in the picture ({R['multi_faces'] * 100:.0f}% of the time): results may be mixed.",
                             f"ظهر وجه آخر في الصورة ({R['multi_faces'] * 100:.0f}% من الوقت): قد تختلط النتائج."), 24, AMBER, bold=True)
        y += 96
    if R.get("no_speech"):
        d.rounded_rectangle([PAD, y, W - PAD, y + 76], radius=14, fill=(253, 236, 236))
        P.text(20, y + 20, T("No answer was heard: this score is not meaningful.",
                             "لم تُسمع إجابة: هذه النتيجة غير معبّرة."), 26, RED, bold=True)
        y += 96
    y = P.para(0, y, T("Percentile: the share of dataset clips that strangers rated lower than this session.",
                       "النسبة المئوية: نسبة مقاطع البيانات التي قيّمها المشاهدون أقل من هذه الجلسة."), 22, GREY, inner) + 20

    def section(y, en, ar_):
        d.rectangle([PAD, y, W - PAD, y + 58], fill=NAVY)
        P.text(18, y + 13, T(en, ar_), 28, WHITE, bold=True)
        return y + 80

    # ---- indicators
    y = section(y, "Indicators", "المؤشرات")
    for ind in R["indicators"]:
        c, s_en, s_ar = STATUS[ind["status"]]
        d.rounded_rectangle([PAD, y, W - PAD, y + 96], radius=14, fill=LIGHT)
        dx = P.x(32)
        d.ellipse([dx - 14, y + 34, dx + 14, y + 62], fill=c)
        P.text(64, y + 14, T(ind["label_en"], ind["label_ar"]), 28, INK, bold=True)
        P.text(64, y + 56, f"{ind['shown']}   ({T('target', 'الهدف')} {ind['target']})", 22, GREY)
        P.pill(18, y + 28, T(s_en, s_ar), 22, c, end=True)
        y += 108
    y += 16

    # ---- one card per question
    Q = R.get("questions") or []
    if len(Q) > 1:
        y = section(y, "By question", "حسب السؤال")
        for q in Q:
            top = y
            y += 18
            if q["pct"] is not None:
                c = GREEN if q["pct"] >= 50 else (AMBER if q["pct"] >= 25 else RED)
                score = f"{q['pct']:.0f}%"
            else:
                c, score = GREY, "—"
            cxq = P.x(40)
            d.ellipse([cxq - 22, y, cxq + 22, y + 44], fill=NAVY)
            draw_text(d, (cxq, y + 22), str(q["n"]), font(24, bold=True), WHITE, anchor="mm")
            y = P.para(78, y + 4, T(q["q_en"], q["q_ar"]), 28, INK, inner - 110, bold=True) + 8
            P.pill(78, y, f"{score}  ·  {q['duration']:.0f} {T('s', 'ث')}", 22, c)
            tag = None
            if R.get("best_q") == q["n"]:
                tag = (T("Best answer", "أفضل إجابة"), GREEN)
            elif R.get("worst_q") == q["n"]:
                tag = (T("Weakest answer", "أضعف إجابة"), RED)
            elif q["pct"] is None:
                tag = (T("Short answer", "إجابة قصيرة"), GREY)
            if tag:
                P.pill(20, y, tag[0], 20, tag[1], end=True)
            y += 58
            off = 24
            fw = P.f(20)
            for ind in q["indicators"]:
                colr = STATUS[ind["status"]][0]
                label = f"{T(ind['label_en'], ind['label_ar'])} {ind['shown']}"
                wch = text_w(d, label, fw, AR) + 46
                if off + wch > inner - 20:
                    off = 24; y += 46
                if AR:
                    x1 = W - PAD - off; x0 = x1 - wch
                    d.rounded_rectangle([x0, y, x1, y + 36], radius=18, fill=LIGHT)
                    d.ellipse([x1 - 26, y + 11, x1 - 12, y + 25], fill=colr)
                    P._ar_at(x1 - 34, y + 7, label, fw, INK, "ra")
                else:
                    x0 = PAD + off
                    d.rounded_rectangle([x0, y, x0 + wch, y + 36], radius=18, fill=LIGHT)
                    d.ellipse([x0 + 12, y + 11, x0 + 26, y + 25], fill=colr)
                    draw_text(d, (x0 + 34, y + 7), label, fw, INK)
                off += wch + 10
            y += 52
            if q.get("skipped"):
                y = P.para(24, y, T("Skipped: too short to judge.", "تم تخطّيه: أقصر من أن يُقيَّم."), 22, GREY,
                           inner - 48, bold=True)
            elif q["focus"]:
                f0 = q["focus"][0]
                y = P.para(24, y, T(f"Focus: {f0['en']} ({f0['why_en']})", f"ركّز على: {f0['ar']} ({f0['why_ar']})"),
                           22, RED, inner - 48, bold=True)
            else:
                y = P.para(24, y, T("No weak indicator in this answer.", "لا يوجد مؤشر ضعيف في هذه الإجابة."), 22, GREEN,
                           inner - 48, bold=True)
            y += 14
            d.rounded_rectangle([PAD, top, W - PAD, y], radius=16, outline=(215, 221, 230), width=3)
            y += 18
        y += 8

    # ---- photos
    if worst_img is not None or best_img is not None:
        y = section(y, "Your photo: where to improve", "صورتك: أين تحتاج تحسيناً")
        tiles = []
        if worst_img is not None:
            iss = R["worst"]["issues"] or [("Lowest moment", "أضعف لحظة")]
            tiles.append(annotate(worst_img, iss, RED, T(f"Weakest moment · {R['worst']['pct']:.0f}%",
                                                         f"أضعف لحظة · {R['worst']['pct']:.0f}%"), lang))
        if best_img is not None:
            good = R["best"]["good"] or [("Best moment", "أفضل لحظة")]
            tiles.append(annotate(best_img, good, GREEN, T(f"Best moment · {R['best']['pct']:.0f}%",
                                                           f"أفضل لحظة · {R['best']['pct']:.0f}%"), lang))
        if AR:
            tiles = tiles[::-1]          # weakest on the right for a right-to-left reader
        tw = (inner - 24 * (len(tiles) - 1)) // len(tiles)
        th = 0
        for k, t in enumerate(tiles):
            t = t.resize((tw, int(t.height * tw / t.width)))
            img.paste(t, (PAD + k * (tw + 24), y))
            th = max(th, t.height)
        y += th + 30

    # ---- timeline (time runs left to right in both languages, as in any chart)
    tl = R["timeline"]
    if len(tl) >= 2:
        y = section(y, "During the session", "خلال الجلسة")
        x0, x1, y0, y1 = PAD + 60, W - PAD - 10, y + 10, y + 210
        d.rectangle([x0, y0, x1, y1], fill=LIGHT)
        for p in (25, 50, 75):
            yp = y1 - (y1 - y0) * p / 100
            d.line([x0, yp, x1, yp], fill=(210, 216, 226), width=2)
            draw_text(d, (x0 - 10, yp), f"{p}%", font(18), GREY, anchor="rm")
        tmax = max(tl[-1]["t"], 1e-6)
        for q in (R.get("questions") or [])[1:]:
            xq = x0 + (x1 - x0) * (q["start"] - R.get("t0", 0)) / tmax
            if x0 < xq < x1:
                for yy in range(int(y0), int(y1), 14):
                    d.line([xq, yy, xq, yy + 7], fill=GREY, width=2)
                draw_text(d, (xq + 6, y0 + 4), T(f"Q{q['n']}", f"س{q['n']}"), font(18, ar=AR, bold=True), GREY)
        pts = [(x0 + (x1 - x0) * p["t"] / tmax, y1 - (y1 - y0) * p["pct"] / 100) for p in tl]
        d.line(pts, fill=BLUE, width=6, joint="curve")
        for (px, py) in pts:
            d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=BLUE)
        for i, c in ((R["worst"]["i"], RED), (R["best"]["i"], GREEN)):
            px, py = pts[i]
            d.ellipse([px - 13, py - 13, px + 13, py + 13], outline=c, width=5)
        draw_text(d, (x0, y1 + 12), "0 s", font(18), GREY)
        draw_text(d, (x1, y1 + 12), f"{tmax:.0f} s", font(18), GREY, anchor="ra")
        y = y1 + 56

    # ---- recommendations with their analysis
    y = section(y, "Recommendations and analysis", "التوصيات والتحليل")
    if not R["recommendations"]:
        y = P.para(0, y, T("All measured indicators are in the good range. The score also depends on things these "
                           "indicators do not measure (the voice as a whole, appearance, background, what you say), so keep "
                           "practising with new questions.",
                           "كل المؤشرات المقيسة في النطاق الجيد. تعتمد النتيجة أيضاً على أمور لا تقيسها هذه المؤشرات "
                           "(الصوت ككل، المظهر، الخلفية، مضمون الكلام)، فاستمر في التدريب على أسئلة جديدة."), 26, INK, inner)
    for k, rec in enumerate(R["recommendations"], 1):
        c = STATUS[rec["status"]][0]
        top = y
        y += 18
        P.text(70, y, T(rec["title_en"], rec["title_ar"]), 30, INK, bold=True)
        y += 52
        y = P.para(70, y, T("Analysis: " + rec["why_en"], "التحليل: " + rec["why_ar"]), 23, GREY, inner - 100) + 6
        for h_en, h_ar in zip(rec["how_en"], rec["how_ar"]):
            y = P.para(70, y, "• " + T(h_en, h_ar), 24, INK, inner - 100)
        y += 14
        d.rounded_rectangle([PAD, top, W - PAD, y], radius=16, outline=(215, 221, 230), width=3)
        cxn = P.x(34)
        d.ellipse([cxn - 20, top + 16, cxn + 20, top + 56], fill=c)
        draw_text(d, (cxn, top + 36), str(k), font(24, bold=True), WHITE, anchor="mm")
        y += 18

    if R["strengths"]:
        y += 6
        y = P.para(0, y, T("Strengths: " + ", ".join(s["en"] for s in R["strengths"]),
                           "نقاط القوة: " + "، ".join(s["ar"] for s in R["strengths"])), 26, GREEN, inner, bold=True)

    # ---- footer
    y += 24
    d.rectangle([0, y, W, y + 150], fill=LIGHT)
    y = P.para(0, y + 20, T("Estimates of how strangers would rate a 15-second clip (ChaLearn First Impressions, "
                            "English-speaking videos; not yet tested on Arabic). For practice only, not for hiring decisions.",
                            "تقديرات لانطباع مشاهدين غرباء عن مقطع مدته 15 ثانية (مقاطع باللغة الإنجليزية، ولم يُختبر "
                            "النموذج على العربية بعد). للتدريب فقط وليست لقرارات التوظيف."), 20, GREY, inner)
    return img.crop((0, 0, W, y + 30))


def to_pdf_bytes(img):
    b = io.BytesIO()
    img.convert("RGB").save(b, "PDF", resolution=130)
    return b.getvalue()


def to_png_bytes(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()
