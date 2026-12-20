# Fill the PAU A0 poster template with sentences taken word for word from the
# paper (v7), the paper's own figures/tables, and original illustrations.
import copy, json, re
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

NAVY = RGBColor(0x17, 0x36, 0x50)
BLUE = RGBColor(0x2E, 0x64, 0xB4)
GOLD = RGBColor(0xC9, 0xA2, 0x27)
GREY = RGBColor(0x54, 0x61, 0x6D)
INK = RGBColor(0x1A, 0x1A, 0x1A)
LIGHT = RGBColor(0xF4, 0xF5, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

B = json.load(open("/home/claude/paper/blocks.json"))
PAPER = " ".join([b.get("x", "") for b in B["blocks"]] + [b.get("cap", "") for b in B["blocks"]]
                 + [" ".join(" ".join(r) for r in b["rows"]) for b in B["blocks"] if b["t"] == "table"] + B["refs"])
PAPER_PLAIN = PAPER.replace("**", "").replace("*", "")

# poster reference numbers <- paper reference numbers
CITE = {5: 1, 7: 2, 11: 3, 17: 4}
USED = []


def P(text, renum=None):
    """A sentence (or run of sentences) copied from the paper.
    {c5} = paper citation [5], printed with its poster number.
    {r:paper|poster} = a table/figure pointer, printed with the poster's numbering."""
    paper_form = re.sub(r"\{c(\d+)\}", lambda m: f"[{m.group(1)}]", text)
    paper_form = re.sub(r"\{r:([^|]*)\|[^}]*\}", r"\1", paper_form)
    chk = paper_form.replace("**", "").replace("*", "")
    assert chk in PAPER_PLAIN, "NOT VERBATIM: " + chk[:120]
    USED.append(chk)
    out = re.sub(r"\{c(\d+)\}", lambda m: f"[{CITE[int(m.group(1))]}]", text)
    out = re.sub(r"\{r:[^|]*\|([^}]*)\}", r"\1", out)
    return out


prs = Presentation("/home/claude/tpl/poster.pptx")
slide = prs.slides[0]
S = {sh.name: sh for sh in slide.shapes}


def geo(sh, x, y, w, h):
    sh.left, sh.top, sh.width, sh.height = Inches(x), Inches(y), Inches(w), Inches(h)


def runs(par, text, size, color, bold=False, italic=False):
    parts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for part in parts:
        if not part:
            continue
        r = par.add_run()
        b, i, t = bold, italic, part
        if part.startswith("**"):
            b, t = True, part[2:-2]
        elif part.startswith("*"):
            i, t = (not italic), part[1:-1]
        r.text = t
        f = r.font
        f.size = Pt(size); f.bold = b; f.italic = i; f.color.rgb = color; f.name = "Arial"


def spacing(par, before=0, after=0, line=None):
    pPr = par._p.get_or_add_pPr()
    for tag, val in (("a:spcBef", before), ("a:spcAft", after)):
        e = pPr.find(qn(tag))
        if e is None:
            e = etree.SubElement(pPr, qn(tag))
        for c in list(e):
            e.remove(c)
        etree.SubElement(e, qn("a:spcPts")).set("val", str(int(val * 100)))
    if line:
        ln = pPr.find(qn("a:lnSpc"))
        if ln is None:
            ln = etree.Element(qn("a:lnSpc")); pPr.insert(0, ln)
        etree.SubElement(ln, qn("a:spcPct")).set("val", str(int(line * 1000)))


def bullet(par, char="•", color="C9A227"):
    pPr = par._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.38))); pPr.set("indent", str(-Inches(0.3)))
    bc = etree.SubElement(pPr, qn("a:buClr")); etree.SubElement(bc, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char)


def no_bullet(par):
    pPr = par._p.get_or_add_pPr()
    pPr.set("marL", "0"); pPr.set("indent", "0")
    etree.SubElement(pPr, qn("a:buNone"))


BODY = 26
HEAD = 29


def fill(sh, items, body=BODY, head=HEAD):
    tf = sh.text_frame
    tf.word_wrap = True
    txBody = tf._txBody
    for p in txBody.findall(qn("a:p")):
        txBody.remove(p)
    first = True
    for kind, text in items:
        par = tf._txBody.add_p()
        from pptx.text.text import _Paragraph
        par = _Paragraph(par, tf)
        if kind == "h":
            runs(par, text, head, NAVY, bold=True)
            spacing(par, before=0 if first else 16, after=4)
            no_bullet(par)
        elif kind == "p":
            runs(par, text, body, GREY)
            spacing(par, after=6)
            no_bullet(par)
        elif kind == "i":
            runs(par, text, body, NAVY, italic=True)
            spacing(par, after=6)
            no_bullet(par)
        elif kind == "b":
            runs(par, text, body, GREY)
            spacing(par, after=6)
            bullet(par)
        first = False
    bp = tf._txBody.find(qn("a:bodyPr"))
    for c in list(bp):
        bp.remove(c)
    for k in ("lIns", "rIns", "tIns", "bIns"):
        bp.set(k, "0")


def set_text(sh, text, size=None):
    tf = sh.text_frame
    p0 = tf.paragraphs[0]
    r0 = p0.runs[0]
    r0.text = text
    if size:
        r0.font.size = Pt(size)
    for r in p0.runs[1:]:
        r._r.getparent().remove(r._r)
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)


def caption(sh, label, text, x, y, w):
    set_text(sh, label + " " + text)
    geo(sh, x, y, w, 0.8)


def remove(sh):
    sh._element.getparent().remove(sh._element)


def picture(path, x, y, w, h, name):
    from PIL import Image
    iw, ih = Image.open(path).size
    r = min(w / iw, h / ih)
    pw, ph = iw * r, ih * r
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name
    return pic


def table(rows, x, y, w, widths, name, bold_rows=(), size=20, row_h=0.5):
    n, m = len(rows), len(rows[0])
    gf = slide.shapes.add_table(n, m, Inches(x), Inches(y), Inches(w), Inches(row_h * n))
    gf.name = name
    tb = gf.table
    tbl = gf._element.graphic.graphicData.tbl
    tbl.tblPr.set("firstRow", "1"); tbl.tblPr.set("bandRow", "0")
    sid = tbl.tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # No Style, Table Grid -> we colour cells ourselves
    for j, cw in enumerate(widths):
        tb.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            if i == 0:
                runs(p, val, size, WHITE, bold=True)
                c.fill.solid(); c.fill.fore_color.rgb = NAVY
            else:
                runs(p, val, size, INK, bold=(i in bold_rows))
                c.fill.solid()
                c.fill.fore_color.rgb = RGBColor(0xFB, 0xF4, 0xDF) if i in bold_rows else (LIGHT if i % 2 == 0 else WHITE)
    return gf


def card(x, y, w, h, big, label, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.12
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    bp = tf._txBody.find(qn("a:bodyPr"))
    for k in ("lIns", "rIns"):
        bp.set(k, str(Inches(0.12)))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    runs(p, big, 60, WHITE, bold=True)
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    runs(p2, label, 20, WHITE)
    return shp


# ---------------- header ----------------
set_text(S["poster-title"], B["title"], 60)
geo(S["poster-title"], 5.6, 0.45, 26.6, 2.1)
S["poster-title"].text_frame.word_wrap = True
set_text(S["poster-authors"], "Ismail Zamareh  |  Supervisor: Dr. Haitham Hijazi")
geo(S["poster-authors"], 5.6, 2.62, 26.6, 0.9)
set_text(S["poster-affiliations"], "Palestine Ahliya University  •  MSc in AI and Data Analytics  •  Bethlehem, Palestine")
geo(S["poster-affiliations"], 5.6, 3.55, 26.6, 0.8)

# ---------------- left column: introduction ----------------
fill(S["Text Placeholder 3"], [
    ("h", "Background & problem"),
    ("p", P("First impressions carry considerable weight in employment interviews.")),
    ("h", "Research gap"),
    ("p", P("In this format applicants have little chance to see how they come across, and the practice tools available to them seldom report how accurately they judge nonverbal cues such as the face, the voice or the lighting.")),
    ("h", "Research question"),
    ("i", P("Can frozen, general-purpose pretrained encoders combined with linear models predict the interview score more accurately than the 2017 winner and later published systems, when the evaluation also controls for person leakage?")),
    ("h", "Contribution"),
    ("b", P("a modality ablation showing that, with the same encoders, the voice adds a significant gain over face and scene features;")),
    ("b", P("a pre-registered second experiment that combines our inputs with the visual features of the best later system and exceeds its published score with p<0.05, together with a person-level check showing how much of this gain depends on shared persons;")),
])
geo(S["Text Placeholder 3"], 1.4, 6.85, 8.4, 12.4)
remove(S["Picture Placeholder 2"])
picture("ai_hero.png", 1.4, 19.35, 8.4, 4.75, "fig-1-illustration")
caption(S["fig-1-caption"], "Figure 1.", P("Video interviews and video CVs are now common in recruitment, but candidates get little feedback regarding their initial impression."), 1.4, 24.25, 8.4)

# ---------------- left column: data & methodology ----------------
geo(S["sec-introd"], 1.16, 5.42, 8.84, 20.45)
geo(S["sec-method"], 1.16, 26.25, 8.84, 45.17 - 26.25)
geo(S["sec-method-head"], 1.16, 26.25, 8.84, 1.19)
geo(S["sec-method-title"], 1.35, 26.49, 8.45, 0.83)
fill(S["Text Placeholder 11"], [
    ("h", "Dataset"),
    ("p", P("First Impressions V2 {c5} contains 10,000 clips, each around 15 seconds long, extracted from 3,060 English-language YouTube videos with one person speaking to the camera.")),
    ("h", "Features and model"),
    ("p", P("We extract face and full-frame embeddings using CLIP ViT-L/14, voice embeddings using WavLM, the 88 eGeMAPS prosodic features, and the sentence embedding of the Whisper transcript for each 15-second clip.") + " " +
          P("We fit a ridge regressor for each modality and aggregate their out-of-fold predictions, grouped by person, using a non-negative linear stacker.")),
    ("h", "Leakage and evaluation protocols"),
    ("p", P("Out of 3,060 source videos, 1,894 provide clips to more than one split, and 1,781 out of 2,000 official test clips come from videos that appear in the training or validation set.") + " " +
          P("Therefore, we report results using two protocols:")),
    ("b", P("**A (official):** the challenge split, providing the sole basis for comparison with published results;")),
    ("b", P("**B (by person):** a split by YouTube video identifier using scikit-learn GroupShuffleSplit with seed 42, comprising 6,939/1,533/1,528 clips and guaranteeing that no person appears in more than one partition.")),
])
geo(S["Text Placeholder 11"], 1.4, 27.65, 8.4, 11.7)
remove(S["Picture Placeholder 4"])
picture("/home/claude/poster/nn_fig.png", 1.4, 40.6, 8.4, 3.15, "fig-2-pipeline")
caption(S["fig-2-caption"], "Figure 2.", P("Pipeline. All encoders are frozen."), 1.4, 43.75, 8.4)

# ---------------- middle column: results ----------------
fill(S["Text Placeholder 12"], [
    ("h", "Key findings"),
])
geo(S["Text Placeholder 12"], 11.05, 6.85, 11.0, 0.7)
cy = 7.65
card(11.05, cy, 3.5, 2.55, "0.9280", P("Ours: second experiment, final model (N3)"), BLUE)
card(14.80, cy, 3.5, 2.55, "0.9256", P("Gan *et al.* 2023, visual only"), RGBColor(0x5A, 0x7F, 0xB8))
card(18.55, cy, 3.5, 2.55, "0.9209", P("Kaya *et al.* 2017, challenge winner"), RGBColor(0x8E, 0x9B, 0xAE))
tb = slide.shapes.add_textbox(Inches(11.05), Inches(10.5), Inches(11.0), Inches(7.9))
tb.name = "results-text"
fill(tb, [
    ("p", P("N3 achieved the highest validation score and was selected as the final model {r:(Table IV)|(Table 2)}.") + " " +
          P("On the official test set, it obtained 0.9280 (interval 0.9255–0.9305), surpassing significantly the published score of 0.9256 provided by Gan *et al.* (p=0.029) and outperforming our first model (improvement 0.0016, p<0.001).")),
    ("h", "Comparison with published results"),
    ("p", P("The selected stacking model obtained 0.9264 score on the official test set {r:(Table I, Fig. 2a)|(Table 1, Fig. 3)}.") + " " +
          P("It outperforms the score of 2017 winner by 0.0055.") + " " +
          P("Furthermore, the lower bound of its bootstrap confidence interval (0.9238) is larger than the winner's score, showing a statistically significant difference (p<0.001).")),
    ("h", "Performance margin source"),
    ("p", P("When the WavLM and eGeMAPS voice features were added, the performance improved to 0.9264 according to protocol A and from 0.9169 to 0.9221 according to protocol B.") + " " +
          P("Thus, we find speech encoder responsible for most of the performance improvement over previous work, as the best visual-only system did not use audio at all.")),
])
remove(S["Picture Placeholder 5"]); remove(S["Picture Placeholder 6"]); remove(S["Picture Placeholder 7"])
picture("panel_a.png", 11.05, 19.2, 11.0, 5.5, "fig-3-scores")
caption(S["fig-3-caption"], "Figure 3.", P("Official test scores; the dashed line marks the winner from 2017, while the dotted line marks the challenge baseline."), 11.05, 24.85, 11.0)
picture("panel_bc.png", 11.05, 26.0, 11.0, 5.5, "fig-4-errors")
caption(S["fig-4-caption"], "Figure 4.", P("(b) Predictions versus true scores on the official test set (red: identity line; dashed: least-squares fit).") + " " + P("(c) Mean absolute error by quintiles of the true score."), 11.05, 31.65, 11.0)
# second-experiment table in the Figure 5 slot
t4 = [b for b in B["blocks"] if b["t"] == "table"][3]
caption(S["fig-5-caption"], "Table 2.", P("Second experiment (1 − MAE). The model was chosen on A-validation before the test set was opened."), 11.05, 33.25, 11.0)
rows4 = [[c.replace("*", "") for c in r] for r in t4["rows"]]
for r in rows4:
    for c in r:
        assert c in PAPER_PLAIN, c
table(rows4, 11.05, 34.4, 11.0, [4.4, 1.9, 2.6, 2.1], "results-table-2", bold_rows=[i for i in t4["bold"] if i > 0], size=20, row_h=0.62)
fill(S["Text Placeholder 13"], [
    ("h", "Main takeaway"),
    ("p", P("With the inclusion of the visual features from the top subsequent system and trait predictions, the score was 0.9280, which is significantly higher than its published score of 0.9256 (p=0.029).")),
], body=31, head=32)
hl = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.0), Inches(41.05), Inches(11.1), Inches(3.6))
hl.adjustments[0] = 0.08; hl.fill.solid(); hl.fill.fore_color.rgb = RGBColor(0xFB, 0xF4, 0xDF)
hl.line.color.rgb = GOLD; hl.line.width = Pt(2.5); hl.shadow.inherit = False; hl.name = "takeaway-box"
S["Text Placeholder 13"]._element.addprevious(hl._element)
geo(S["Text Placeholder 13"], 11.35, 41.35, 10.5, 3.1)

# ---------------- right column ----------------
fill(S["Text Placeholder 14"], [
    ("h", "Source of the improvement"),
    ("p", P("First, the frozen embeddings are of very good quality: the score of a single ridge model using all features is already equal to 0.9261, and the stacking provides only a minor additional boost.") + " " +
          P("Second, the audio contribution is quite large: the score of the visual stack is still below the best published visual-only result, and only the WavLM features push the score of the combination above it.")),
    ("h", "Limitations"),
    ("p", P("Hence, the improvements of the second experiment hold on the official benchmark, but not for unseen individuals.") + " " +
          P("All speakers use English and the raters' backgrounds are uncontrolled.")),
    ("h", "Ethics"),
    ("p", P("The model should not be used to screen or rank real applicants {c17}.") + " " +
          P("We provide it only as a practice aid, limit its feedback to the cues which can be controlled by users, and explicitly list its limitations on the screen.")),
])
geo(S["Text Placeholder 14"], 23.31, 6.85, 8.45, 9.7)
remove(S["results-table"])
t1 = [b for b in B["blocks"] if b["t"] == "table"][0]
rows1 = [[c.replace("*", "") for c in r] for r in t1["rows"]]
rows1 = [[re.sub(r" \[\d+\]", "", c) for c in r] for r in rows1]   # paper citation numbers dropped inside the table
caption(S["results-table-caption"], "Table 1.", P("Official test set (protocol A), interview score."), 23.4, 16.75, 8.3)
table(rows1, 23.4, 17.25, 8.3, [4.2, 1.6, 2.5], "results-table-1", bold_rows=[i for i in t1["bold"] if i > 0], size=17, row_h=0.5)
geo(S["sec-discus"], 23.11, 5.42, 8.84, 18.0)

# conclusions
y0 = 23.8
geo(S["sec-conclu"], 23.11, y0, 8.84, 12.8)
geo(S["sec-conclu-head"], 23.11, y0, 8.84, 1.19)
geo(S["sec-conclu-title"], 23.31, y0 + 0.23, 8.45, 0.83)
fill(S["Text Placeholder 15"], [
    ("h", "Conclusion"),
    ("p", P("The frozen features of CLIP, WavLM, eGeMAPS, and Whisper, in addition to a single ridge regressor for each modality and a non-negative linear stacker, predicted ChaLearn interview scores with an official test-set 1 − MAE of 0.9264.")),
    ("h", "Future work"),
    ("p", P("A small dataset of mock interview videos, recorded with consent and rated by Arabic speakers, will help us to investigate how these impressions generalize across languages and cultures.")),
])
geo(S["Text Placeholder 15"], 23.31, y0 + 1.4, 8.45, 5.6)
remove(S["Picture Placeholder 8"])
picture("ai_demo.png", 23.31, y0 + 7.1, 8.45, 4.1, "fig-6-demo")
caption(S["fig-6-caption"], "Figure 5.", P("The model can now be accessed via live practice demonstration, where its limitations are also shown along with the scores."), 23.31, y0 + 11.25, 8.45)

# references
y1 = y0 + 12.8 + 0.4
geo(S["sec-refere"], 23.11, y1, 8.84, 4.95)
geo(S["sec-refere-head"], 23.11, y1, 8.84, 1.19)
geo(S["sec-refere-title"], 23.31, y1 + 0.23, 8.45, 0.83)
refs = [B["refs"][k - 1] for k in sorted(CITE, key=lambda k: CITE[k])]
tf = S["Text Placeholder 16"]
fill(tf, [("p", f"[{i+1}] " + r) for i, r in enumerate(refs)], body=15)
geo(tf, 23.31, y1 + 1.35, 8.45, 3.5)

# project resources
y2 = y1 + 4.95 + 0.35
geo(S["sec-acknow"], 23.11, y2, 8.84, 45.17 - y2)
geo(S["sec-acknow-head"], 23.11, y2, 8.84, 1.19)
geo(S["sec-acknow-title"], 23.31, y2 + 0.23, 8.45, 0.83)
fill(S["Text Placeholder 17"], [
    ("h", "Contact"),
    ("p", "github.com/Ismailzamareh/interview-coach"),
    ("p", "ismail.zamareh@gmail.com"),
], body=20, head=26)
geo(S["Text Placeholder 17"], 23.31, y2 + 1.4, 6.6, 1.6)
remove(S["qr-slot"])
picture("qr.png", 30.1, y2 + 1.3, 1.5, 1.5, "qr-code")
remove(S["qr-slot-hint"])

if slide.has_notes_slide:
    slide.notes_slide.notes_text_frame.text = ""
prs.save("/home/claude/poster/poster_interview_coach.pptx")
json.dump(USED, open("/home/claude/poster/used_sentences.json", "w"), ensure_ascii=False, indent=1)
print("saved; verbatim sentences:", len(USED))
