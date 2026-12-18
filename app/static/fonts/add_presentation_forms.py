"""Add Arabic presentation-form code points to a font's cmap (for Pillow without libraqm,
where arabic_reshaper outputs presentation forms). Glyphs come from the font's own GSUB."""
import sys, unicodedata
from fontTools.ttLib import TTFont

def patch(path):
    f = TTFont(path)
    cmap = f.getBestCmap()
    gsub = f["GSUB"].table
    feat = {}
    for fr in gsub.FeatureList.FeatureRecord:
        feat.setdefault(fr.FeatureTag, set()).update(fr.Feature.LookupListIndex)
    def single(tag):
        m = {}
        for li in feat.get(tag, ()):
            for st in gsub.LookupList.Lookup[li].SubTable:
                if hasattr(st, "mapping"):
                    m.update(st.mapping)
        return m
    forms = {"<initial>": single("init"), "<medial>": single("medi"), "<final>": single("fina")}
    ligs = {}
    for tag in ("rlig", "liga", "ccmp"):
        for li in feat.get(tag, ()):
            for st in gsub.LookupList.Lookup[li].SubTable:
                if hasattr(st, "ligatures"):
                    for first, lst in st.ligatures.items():
                        for lg in lst:
                            ligs[(first, *lg.Component)] = lg.LigGlyph
    add = {}
    for cp in list(range(0xFB50, 0xFE00)) + list(range(0xFE70, 0xFF00)):
        if cp in cmap:
            continue
        dec = unicodedata.decomposition(chr(cp)).split()
        if len(dec) < 2:
            continue
        tag, bases = dec[0], [int(x, 16) for x in dec[1:]]
        if any(b not in cmap for b in bases):
            continue
        gl = [cmap[b] for b in bases]
        if len(gl) == 1:
            if tag == "<isolated>":
                add[cp] = gl[0]
            elif tag in forms and gl[0] in forms[tag]:
                add[cp] = forms[tag][gl[0]]
        else:   # ligatures such as lam-alef: try the plain and the positional first glyph
            cands = [tuple(gl)]
            for t in ("<initial>", "<medial>"):
                if gl[0] in forms[t]:
                    cands.append((forms[t][gl[0]], *gl[1:]))
            fin = forms["<final>"]
            cands += [(c[0], *[fin.get(g, g) for g in c[1:]]) for c in list(cands)]
            for c in cands:
                if c in ligs:
                    add[cp] = ligs[c]; break
    for t in f["cmap"].tables:
        if t.isUnicode():
            t.cmap.update(add)
    f.save(path)
    return len(add)

for p in sys.argv[1:]:
    print(p, patch(p))
