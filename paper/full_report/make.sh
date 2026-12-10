set -e
cd "$(dirname "$0")"
python3 build_full.py
pandoc full_report_built.md -f markdown+tex_math_dollars -o full_report.pdf --pdf-engine=xelatex -H hdr.tex -V mainfont="TeX Gyre Termes" -V geometry:margin=2.2cm -V fontsize=11pt -V colorlinks=true --toc -V toc-title="Contents"
pandoc full_report_built.md -f markdown+tex_math_dollars -o full_report.docx --reference-doc=custom-reference.docx
python3 - <<'P'
import docx
from docx.shared import Pt
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
d=docx.Document('full_report.docx')
for t in d.tables:
    pr=t._tbl.tblPr
    b=OxmlElement('w:tblBorders')
    for e in ['top','bottom','insideH']:
        x=OxmlElement('w:'+e); x.set(qn('w:val'),'single'); x.set(qn('w:sz'),'4'); x.set(qn('w:color'),'000000'); b.append(x)
    pr.append(b)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs: r.font.size=Pt(9.5)
d.save('full_report.docx')
P
zip -d full_report.docx '*/' >/dev/null 2>&1 || true
