import re, subprocess, sys
import os
HERE=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(HERE,'..','build','build_tex.py')).read()
ns={}; exec(src[:src.index('s=open("paper_body.tex")')],ns); BIB=ns['BIB']
BIB["oquab2024dinov2"]=r"M.~Oquab \emph{et al.}, ``DINOv2: Learning robust visual features without supervision,'' \emph{Trans. Machine Learning Research (TMLR)}, 2024."
md=open('full_report.md').read()
order=[]
def rep(m):
    keys=[k.strip().lstrip('@') for k in m.group(1).split(';')]
    for k in keys:
        assert k in BIB,k
        if k not in order: order.append(k)
    return "["+", ".join(str(order.index(k)+1) for k in keys)+"]"
md=re.sub(r"\[(@[^\]]+)\]",rep,md)
def tex2txt(t):
    out=subprocess.run(["pandoc","-f","latex","-t","markdown"],input=t,capture_output=True,text=True).stdout.strip()
    return re.sub(r"\s+"," ",out)
refs="\n\n".join(f"[{i+1}] {tex2txt(BIB[k])}" for i,k in enumerate(order))
md=md.replace("[[REFS]]",refs)
open('full_report_built.md','w').write(md)
print(len(order),"refs; unused:",[k for k in BIB if k not in order])
