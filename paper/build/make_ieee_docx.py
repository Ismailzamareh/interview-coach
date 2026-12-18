# Pour the paper text (blocks.json, built from paper_body.tex) into the official
# IEEE conference Word template, using only the template's own styles.
import copy, json, re, sys
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches

TPL = "/home/claude/tpl/conv/ieee.docx"
OUT = sys.argv[1] if len(sys.argv) > 1 else "paper_ieee.docx"
B = json.load(open("blocks.json"))

doc = Document(TPL)
body = doc.element.body
els = list(body)
title_tpl = copy.deepcopy(els[0])
author_tpl = copy.deepcopy(els[3])
sect_single = copy.deepcopy(els[2])     # end of single-column title part
sect_twocol = copy.deepcopy(els[100])   # end of two-column body part
final_sect = copy.deepcopy(els[102])
by_style = {}
for el in body.iter(qn("w:p")):
    st = el.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    if st is not None and st.get(qn("w:val")) not in by_style:
        by_style[st.get(qn("w:val"))] = copy.deepcopy(el)
tbl_tpl = copy.deepcopy([e for e in els if e.tag == qn("w:tbl")][0])
for e in list(body):
    body.remove(e)

# blank the placeholder copyright line in the template footers
for s in doc.sections:
    for f in (s.footer, s.first_page_footer, s.even_page_footer):
        for p in f.paragraphs:
            for r in p.runs:
                r.text = ""


def new_par(style_key, keep_numpr=True, keep_ind=True):
    """Empty paragraph that carries the template paragraph's pPr."""
    src = by_style[style_key]
    p = OxmlElement("w:p")
    ppr = copy.deepcopy(src.find(qn("w:pPr")))
    if not keep_numpr:
        n = ppr.find(qn("w:numPr"))
        if n is not None:
            ppr.remove(n)
    if not keep_ind:
        n = ppr.find(qn("w:ind"))
        if n is not None:
            ppr.remove(n)
    p.append(ppr)
    return p


def add_run(p, text, b=False, i=False, sz=None, vert=None):
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    if b:
        rpr.append(OxmlElement("w:b"))
    if i:
        rpr.append(OxmlElement("w:i"))
        rpr.append(OxmlElement("w:iCs"))
    if sz:
        for tag in ("w:sz", "w:szCs"):
            e = OxmlElement(tag); e.set(qn("w:val"), str(sz)); rpr.append(e)
    r.append(rpr)
    t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = text
    r.append(t)
    p.append(r)
    return r


def add_md(p, text, base_b=False, base_i=False, lead_italic=False):
    """**bold** and *italic* markup from blocks.json -> runs.
    In the IEEE template run-in heads are italic, so a leading **head.** becomes italic."""
    parts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    first = True
    for part in parts:
        if not part:
            continue
        if part.startswith("**"):
            t = part[2:-2]
            if lead_italic and first:
                add_run(p, t, i=True)
            else:
                add_run(p, t, b=True, i=base_i)
        elif part.startswith("*"):
            add_run(p, part[1:-1], b=base_b, i=not base_i)
        else:
            add_run(p, part, b=base_b, i=base_i)
        first = False


def append(el):
    body.append(el)


# ---- title and author (single column) ----
p = copy.deepcopy(title_tpl)
for r in p.findall(qn("w:r")):
    p.remove(r)
add_run(p, B["title"])
append(p)

p = copy.deepcopy(author_tpl)
for r in p.findall(qn("w:r")):
    p.remove(r)
lines = [("Ismail Zamareh", False), ("MSc in AI and Data Analytics", True),
         ("Palestine Ahliya University", False), ("Bethlehem, Palestine", False),
         ("ismail.zamareh@gmail.com", False)]
for k, (t, it) in enumerate(lines):
    r = add_run(p, t, i=it, sz=18)
    if k < len(lines) - 1:
        r.append(OxmlElement("w:br"))
spc = p.find(qn("w:pPr")).find(qn("w:spacing"))
spc.set(qn("w:after"), "320")
append(p)
append(copy.deepcopy(sect_single))

# ---- body (two columns) ----
img_n = 0
for blk in B["blocks"]:
    t = blk["t"]
    if t == "abstract":
        p = new_par("Abstract")
        add_run(p, "Abstract", i=True)
        add_md(p, "—" + blk["x"])
        append(p)
    elif t == "keywords":
        p = new_par("Keywords")
        add_run(p, "Keywords—" + blk["x"].strip())
        append(p)
    elif t == "h1":
        p = new_par("Heading1"); add_run(p, blk["x"]); append(p)
    elif t == "h2":
        p = new_par("Heading2"); add_run(p, blk["x"]); append(p)
    elif t == "p":
        p = new_par("BodyText")
        x = blk["x"]
        if x.startswith("*") and not x.startswith("**"):          # research question (italic)
            add_md(p, x)
        else:
            add_md(p, x, lead_italic=True)
        append(p)
    elif t == "bul":
        p = new_par("bulletlist")
        add_md(p, blk["x"])
        append(p)
    elif t == "fig":
        wide = blk["wide"]
        if wide:   # full-width figure: single-column section around it
            sp = copy.deepcopy(sect_twocol); append(sp)
        p = OxmlElement("w:p"); ppr = OxmlElement("w:pPr")
        jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); ppr.append(jc)
        sp_ = OxmlElement("w:spacing"); sp_.set(qn("w:before"), "120"); sp_.set(qn("w:after"), "60"); ppr.append(sp_)
        kn = OxmlElement("w:keepNext"); ppr.insert(0, kn)
        p.append(ppr); append(p)
        from docx.text.paragraph import Paragraph
        Paragraph(p, doc._body).add_run().add_picture(blk["file"], width=Inches(7.0 if wide else 3.3))
        cap = new_par("figurecaption")
        add_md(cap, re.sub(r"^Fig\. \d+\. ", "", blk["cap"]))
        append(cap)
        if wide:   # continuous single-column section, no footer refs
            sp = OxmlElement("w:p"); ppr = OxmlElement("w:pPr"); ppr.append(copy.deepcopy(final_sect)); sp.append(ppr); append(sp)
    elif t == "table":
        cap = new_par("tablehead")
        cap.find(qn("w:pPr")).insert(1, OxmlElement("w:keepNext"))
        add_md(cap, re.sub(r"^TABLE [IVX]+\. ", "", blk["cap"]))
        append(cap)
        rows = blk["rows"]; ncol = len(rows[0])
        total = 5000
        first = {5: 1800, 4: 2000, 3: 2400}[ncol]
        widths = [first] + [(total - first) // (ncol - 1)] * (ncol - 1)
        tbl = OxmlElement("w:tbl")
        tblpr = copy.deepcopy(tbl_tpl.find(qn("w:tblPr")))
        tblpr.find(qn("w:tblW")).set(qn("w:w"), str(sum(widths)))
        tbl.append(tblpr)
        grid = OxmlElement("w:tblGrid")
        for w in widths:
            g = OxmlElement("w:gridCol"); g.set(qn("w:w"), str(w)); grid.append(g)
        tbl.append(grid)
        for ri, row in enumerate(rows):
            tr = OxmlElement("w:tr")
            trpr = OxmlElement("w:trPr"); trpr.append(OxmlElement("w:cantSplit"))
            if ri == 0:
                trpr.append(OxmlElement("w:tblHeader"))
            tr.append(trpr)
            for ci, cell in enumerate(row):
                tc = OxmlElement("w:tc"); tcpr = OxmlElement("w:tcPr")
                tw = OxmlElement("w:tcW"); tw.set(qn("w:w"), str(widths[ci])); tw.set(qn("w:type"), "dxa"); tcpr.append(tw)
                bd = OxmlElement("w:tcBorders")
                for side in ("top", "left", "bottom", "right"):
                    e = OxmlElement("w:" + side); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "2")
                    e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); bd.append(e)
                tcpr.append(bd)
                va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcpr.append(va)
                tc.append(tcpr)
                cp = new_par("tablecolhead" if ri == 0 else "tablecopy")
                ppr = cp.find(qn("w:pPr"))
                if ri > 0:
                    jc = ppr.find(qn("w:jc"))
                    if jc is None:
                        jc = OxmlElement("w:jc"); ppr.append(jc)
                    jc.set(qn("w:val"), "center" if ci > 0 else "left")
                if ri < len(rows) - 1:
                    ppr.insert(1, OxmlElement("w:keepNext"))
                add_md(cp, cell, base_b=(ri in blk["bold"] and ri > 0))
                tc.append(cp); tr.append(tc)
            tbl.append(tr)
        append(tbl)
        sp = new_par("BodyText"); sp.find(qn("w:pPr")).append(OxmlElement("w:spacing"))
        sp.find(qn("w:pPr")).find(qn("w:spacing")).set(qn("w:after"), "0")
        append(sp)

# references
p = new_par("Heading5"); add_run(p, "References"); append(p)
for ref in B["refs"]:
    p = new_par("references")
    add_md(p, ref)
    append(p)
append(copy.deepcopy(sect_twocol))
body.append(final_sect)
doc.save(OUT)
import zipfile, shutil, os
tmp = OUT + ".tmp"
with zipfile.ZipFile(OUT) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if re.match(r"word/footer\d*\.xml", it.filename):
            data = re.sub(rb"(<w:t[^>]*>)[^<]*(</w:t>)", rb"\1\2", data)
        zo.writestr(it, data)
shutil.move(tmp, OUT)
print("saved", OUT)
