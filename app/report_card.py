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


def annotate(img, labels, colour, title_en, title_ar):
    """The participant's photo with coloured labels for what happened at that moment."""
    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width - 1, img.height - 1], outline=colour, width=8)
    y = 16
    f = font(22, bold=True); fa = font(22, ar=True, bold=True)
    for en, ar in labels[:3]:
        w, h = pill(d, 16, y, en, f, colour)
        pill(d, img.width - 16, y, ar, fa, colour, ar=True, right=True)
        y += h + 8
    band_h = 46
    d.rectangle([0, img.height - band_h, img.width, img.height], fill=(0, 0, 0))
    draw_text(d, (16, img.height - band_h + 11), title_en, font(22, bold=True), WHITE)
    draw_text(d, (img.width - 16, img.height - band_h + 9), title_ar, font(22, ar=True, bold=True), WHITE, ar=True)
    return img


def ring(d, cx, cy, r, pct, colour):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=LIGHT, width=26)
    d.arc([cx - r, cy - r, cx + r, cy + r], start=-90, end=-90 + 360 * pct / 100, fill=colour, width=26)


def build(report, name, worst_img=None, best_img=None):
    """report: from app.coach.analyse. worst_img / best_img: PIL images of the participant (or None)."""
    R = report
    img = Image.new("RGB", (W, 5200), WHITE)
    d = ImageDraw.Draw(img)
    inner = W - 2 * PAD

    # ---- header
    d.rectangle([0, 0, W, 230], fill=NAVY)
    draw_text(d, (PAD, 40), "Interview Coach", font(54, bold=True), WHITE)
    draw_text(d, (W - PAD, 44), "مدرّب المقابلات", font(46, ar=True, bold=True), WHITE, ar=True)
    draw_text(d, (PAD, 120), name, font(36, bold=True), GOLD)
    draw_text(d, (PAD, 172), time.strftime("%d-%m-%Y  %H:%M") + f"   ·   {R['duration']:.0f} s",
              font(26), (200, 210, 225))
    draw_text(d, (W - PAD, 170), "تقرير جلسة التدريب", font(28, ar=True), (200, 210, 225), ar=True)
    y = 270

    # ---- score
    col = GREEN if R["interview_pct"] >= 50 else (AMBER if R["interview_pct"] >= 25 else RED)
    ring(d, PAD + 150, y + 150, 130, R["interview_pct"], col)
    draw_text(d, (PAD + 150, y + 135), f"{R['interview_pct']:.0f}%", font(64, bold=True), INK, anchor="mm")
    draw_text(d, (PAD + 150, y + 190), "percentile", font(22), GREY, anchor="mm")
    x2 = PAD + 340
    draw_text(d, (x2, y + 10), "Interview impression", font(34, bold=True), INK)
    draw_text(d, (W - PAD, y + 56), "انطباع المقابلة", font(32, ar=True, bold=True), INK, ar=True)
    pill(d, x2, y + 104, R["band_en"], font(24, bold=True), col)
    pill(d, W - PAD, y + 104, R["band_ar"], font(24, ar=True, bold=True), col, ar=True, right=True)
    yy = y + 176
    for en, ar, v, c in [("Calm", "الهدوء", R["calm_pct"], BLUE), ("Energy", "الحيوية", R["energy_pct"], GOLD)]:
        draw_text(d, (x2, yy), f"{en}  {v:.0f}%", font(24, bold=True), INK)
        draw_text(d, (W - PAD, yy), ar, font(24, ar=True), GREY, ar=True)
        d.rounded_rectangle([x2, yy + 36, W - PAD, yy + 52], radius=8, fill=LIGHT)
        d.rounded_rectangle([x2, yy + 36, x2 + (W - PAD - x2) * v / 100, yy + 52], radius=8, fill=c)
        yy += 70
    y += 330
    if R.get("no_speech"):
        d.rounded_rectangle([PAD, y, W - PAD, y + 112], radius=14, fill=(253, 236, 236))
        draw_text(d, (PAD + 20, y + 16), "No answer was heard: this score is not meaningful.", font(26, bold=True), RED)
        draw_text(d, (W - PAD - 20, y + 62), "لم تُسمع إجابة: هذه النتيجة غير معبّرة.", font(26, ar=True, bold=True), RED, ar=True)
        y += 132
    y = paragraph(d, PAD, y, "Percentile: the share of dataset clips that strangers rated lower than this session.",
                  font(22), GREY, inner)
    y = paragraph(d, PAD, y, "النسبة المئوية: نسبة مقاطع البيانات التي قيّمها المشاهدون أقل من هذه الجلسة.",
                  font(22, ar=True), GREY, inner, ar=True) + 20

    # ---- indicators
    def section(y, en, ar):
        d.rectangle([PAD, y, W - PAD, y + 58], fill=NAVY)
        draw_text(d, (PAD + 18, y + 14), en, font(28, bold=True), WHITE)
        draw_text(d, (W - PAD - 18, y + 12), ar, font(28, ar=True, bold=True), WHITE, ar=True)
        return y + 80

    y = section(y, "Indicators", "المؤشرات")
    for ind in R["indicators"]:
        c, s_en, s_ar = STATUS[ind["status"]]
        d.rounded_rectangle([PAD, y, W - PAD, y + 96], radius=14, fill=LIGHT)
        d.ellipse([PAD + 18, y + 34, PAD + 46, y + 62], fill=c)
        draw_text(d, (PAD + 64, y + 14), ind["label_en"], font(28, bold=True), INK)
        draw_text(d, (PAD + 64, y + 54), f"{ind['shown']}   (target {ind['target']})", font(22), GREY)
        draw_text(d, (W - PAD - 18, y + 12), ind["label_ar"], font(26, ar=True, bold=True), INK, ar=True)
        pill(d, W - PAD - 18, y + 50, f"{s_en} · {s_ar}", font(20, ar=True, bold=True), c, ar=False, right=True)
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
            d.ellipse([PAD + 18, y, PAD + 62, y + 44], fill=NAVY)
            draw_text(d, (PAD + 40, y + 22), str(q["n"]), font(24, bold=True), WHITE, anchor="mm")
            draw_text(d, (PAD + 78, y + 2), q["q_en"], font(26, bold=True), INK)
            draw_text(d, (W - PAD - 20, y + 40), q["q_ar"], font(26, ar=True, bold=True), INK, ar=True)
            y += 84
            pill(d, PAD + 78, y, f"{score}  ·  {q['duration']:.0f} s", font(22, bold=True), c)
            tag = None
            if R.get("best_q") == q["n"]:
                tag = ("Best answer · أفضل إجابة", GREEN)
            elif R.get("worst_q") == q["n"]:
                tag = ("Weakest answer · أضعف إجابة", RED)
            elif q["pct"] is None:
                tag = ("Short answer · إجابة قصيرة", GREY)
            if tag:
                pill(d, W - PAD - 20, y, tag[0], font(20, bold=True), tag[1], right=True)
            y += 58
            # indicator chips
            x = PAD + 24
            for ind in q["indicators"]:
                col = STATUS[ind["status"]][0]
                label = f"{ind['label_en']} {ind['shown']}"
                fw = font(20)
                wch = text_w(d, label, fw) + 46
                if x + wch > W - PAD - 20:
                    x = PAD + 24; y += 46
                d.rounded_rectangle([x, y, x + wch, y + 36], radius=18, fill=LIGHT)
                d.ellipse([x + 12, y + 11, x + 26, y + 25], fill=col)
                draw_text(d, (x + 34, y + 7), label, fw, INK)
                x += wch + 10
            y += 52
            if q.get("skipped"):
                y = paragraph(d, PAD + 24, y, "Skipped: too short to judge.", font(22, bold=True), GREY, inner - 48)
                y = paragraph(d, PAD + 24, y, "تم تخطّيه: أقصر من أن يُقيَّم.", font(22, ar=True, bold=True), GREY,
                              inner - 48, ar=True)
            elif q["focus"]:
                f0 = q["focus"][0]
                y = paragraph(d, PAD + 24, y, f"Focus: {f0['en']} ({f0['why_en']})", font(22, bold=True), RED, inner - 48)
                y = paragraph(d, PAD + 24, y, f"ركّز على: {f0['ar']} ({f0['why_ar']})", font(22, ar=True, bold=True), RED,
                              inner - 48, ar=True)
            else:
                y = paragraph(d, PAD + 24, y, "No weak indicator in this answer.", font(22, bold=True), GREEN, inner - 48)
                y = paragraph(d, PAD + 24, y, "لا يوجد مؤشر ضعيف في هذه الإجابة.", font(22, ar=True, bold=True), GREEN,
                              inner - 48, ar=True)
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
            tiles.append(annotate(worst_img, iss, RED, f"Weakest moment · {R['worst']['pct']:.0f}%",
                                  f"أضعف لحظة · {R['worst']['pct']:.0f}%"))
        if best_img is not None:
            good = R["best"]["good"] or [("Best moment", "أفضل لحظة")]
            tiles.append(annotate(best_img, good, GREEN, f"Best moment · {R['best']['pct']:.0f}%",
                                  f"أفضل لحظة · {R['best']['pct']:.0f}%"))
        tw = (inner - 24 * (len(tiles) - 1)) // len(tiles)
        th = 0
        for k, t in enumerate(tiles):
            t = t.resize((tw, int(t.height * tw / t.width)))
            img.paste(t, (PAD + k * (tw + 24), y))
            th = max(th, t.height)
        y += th + 30

    # ---- timeline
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
                draw_text(d, (xq + 6, y0 + 4), f"Q{q['n']}", font(18, bold=True), GREY)
        pts = [(x0 + (x1 - x0) * p["t"] / tmax, y1 - (y1 - y0) * p["pct"] / 100) for p in tl]
        d.line(pts, fill=BLUE, width=6, joint="curve")
        for (px, py), p in zip(pts, tl):
            d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=BLUE)
        wi, bi = R["worst"]["i"], R["best"]["i"]
        for i, c in ((wi, RED), (bi, GREEN)):
            px, py = pts[i]
            d.ellipse([px - 13, py - 13, px + 13, py + 13], outline=c, width=5)
        draw_text(d, (x0, y1 + 12), "0 s", font(18), GREY)
        draw_text(d, (x1, y1 + 12), f"{tmax:.0f} s", font(18), GREY, anchor="ra")
        y = y1 + 56

    # ---- recommendations with their analysis
    y = section(y, "Recommendations and analysis", "التوصيات والتحليل")
    if not R["recommendations"]:
        y = paragraph(d, PAD, y, "All measured indicators are in the good range. The score also depends on things these "
                      "indicators do not measure (the voice as a whole, appearance, background, what you say), so keep "
                      "practising with new questions.", font(26), INK, inner)
        y = paragraph(d, PAD, y, "كل المؤشرات المقيسة في النطاق الجيد. تعتمد النتيجة أيضاً على أمور لا تقيسها هذه المؤشرات "
                      "(الصوت ككل، المظهر، الخلفية، مضمون الكلام)، فاستمر في التدريب على أسئلة جديدة.",
                      font(26, ar=True), INK, inner, ar=True)
    for k, rec in enumerate(R["recommendations"], 1):
        c = STATUS[rec["status"]][0]
        top = y
        y += 18
        draw_text(d, (PAD + 70, y), rec["title_en"], font(30, bold=True), INK)
        draw_text(d, (W - PAD - 24, y), rec["title_ar"], font(30, ar=True, bold=True), INK, ar=True)
        y += 52
        y = paragraph(d, PAD + 70, y, "Analysis: " + rec["why_en"], font(23), GREY, inner - 100)
        y = paragraph(d, PAD + 70, y, "التحليل: " + rec["why_ar"], font(23, ar=True), GREY, inner - 94, ar=True) + 6
        for h_en, h_ar in zip(rec["how_en"], rec["how_ar"]):
            y = paragraph(d, PAD + 70, y, "• " + h_en, font(24), INK, inner - 100)
            y = paragraph(d, PAD + 70, y, "• " + h_ar, font(24, ar=True), INK, inner - 94, ar=True)
        y += 14
        d.rounded_rectangle([PAD, top, W - PAD, y], radius=16, outline=(215, 221, 230), width=3)
        d.ellipse([PAD + 14, top + 16, PAD + 54, top + 56], fill=c)
        draw_text(d, (PAD + 34, top + 36), str(k), font(24, bold=True), WHITE, anchor="mm")
        y += 18

    if R["strengths"]:
        y += 6
        y = paragraph(d, PAD, y, "Strengths: " + ", ".join(s["en"] for s in R["strengths"]), font(26, bold=True), GREEN, inner)
        y = paragraph(d, PAD, y, "نقاط القوة: " + "، ".join(s["ar"] for s in R["strengths"]),
                      font(26, ar=True, bold=True), GREEN, inner, ar=True)

    # ---- footer
    y += 24
    d.rectangle([0, y, W, y + 190], fill=LIGHT)
    y = paragraph(d, PAD, y + 20, "Estimates of how strangers would rate a 15-second clip (ChaLearn First Impressions, "
                  "English-speaking videos; not yet tested on Arabic). For practice only, not for hiring decisions.",
                  font(20), GREY, inner)
    y = paragraph(d, PAD, y, "تقديرات لانطباع مشاهدين غرباء عن مقطع مدته 15 ثانية (مقاطع باللغة الإنجليزية، ولم يُختبر النموذج "
                  "على العربية بعد). للتدريب فقط وليست لقرارات التوظيف.", font(20, ar=True), GREY, inner, ar=True)
    return img.crop((0, 0, W, y + 30))


def to_pdf_bytes(img):
    b = io.BytesIO()
    img.convert("RGB").save(b, "PDF", resolution=130)
    return b.getvalue()


def to_png_bytes(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()
