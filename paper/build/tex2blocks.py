import re, json
refs=json.load(open("refs.json")); order=refs["order"]
num={k:i+1 for i,k in enumerate(order)}
src=open("paper_body.tex").read()
body=src[src.index("\\maketitle")+len("\\maketitle"):src.index("%BIB%")]
title=re.search(r"\\title\{(.*?)\}\n",src,re.S).group(1)

def cites(m):
    ks=[k.strip() for k in m.group(1).split(",")]; ns=sorted(num[k] for k in ks)
    # IEEE style ranges
    out=[];i=0
    while i<len(ns):
        j=i
        while j+1<len(ns) and ns[j+1]==ns[j]+1: j+=1
        out.append(f"[{ns[i]}]" if j==i else (f"[{ns[i]}], [{ns[j]}]" if j==i+1 else f"[{ns[i]}]–[{ns[j]}]")); i=j+1
    return ", ".join(out)
MATH=[(r"1-\\text{MAE}","1 − MAE"),(r"\\alpha\\in\\{1,\\dots,3\\cdot10^4\\}","α ∈ {1, …, 3·10⁴}"),(r"\\delta=0.05","δ = 0.05"),
      (r"\\sigma(a)","σ(a)"),(r"-1","−1"),(r"b(\\Delta t)=\\sum_{k=1}^{8} a_k\\cos(\\pi k\\Delta t)+b_k\\sin(\\pi k\\Delta t)","b(Δt) = Σₖ₌₁⁸ aₖ cos(πkΔt) + bₖ sin(πkΔt)"),
      (r"\\Delta t\\in[-1,1]","Δt ∈ [−1, 1]"),(r"[0,1]","[0, 1]"),(r"r=0.77","r = 0.77"),(r"R^2=0.60","R² = 0.60"),(r"r=0.39","r = 0.39"),
      (r"\\pm","±"),(r"k","k"),(r"a","a"),(r"-","−")]
def math(m):
    t=m.group(1)
    for a,b in MATH:
        if t==a.replace("\\\\","\\"): return b
    t2=t
    for a,b in MATH:
        t2=t2.replace(a.replace("\\\\","\\"),b)
    return t2
def inline(t):
    t=re.sub(r"~\\cite\{([^}]*)\}",lambda m:" "+cites(m),t)
    t=re.sub(r"\\cite\{([^}]*)\}",cites,t)
    t=re.sub(r"\$(.*?)\$",math,t)
    t=re.sub(r"\\textbf\{([^}]*)\}",r"**\1**",t)
    t=re.sub(r"\\emph\{([^}]*)\}",r"*\1*",t)
    t=re.sub(r"\\texttt\{([^}]*)\}",r"\1",t)
    t=re.sub(r"\\url\{([^}]*)\}",r"\1",t)
    t=t.replace("\\ref{fig:pipeline}","1").replace("\\ref{fig:results}","2").replace("\\ref{sec:temporal}","IV-C")
    t=t.replace("Table~\\ref{tab:main}","Table I").replace("Table~\\ref{tab:modal}","Table II").replace("Table~\\ref{tab:ablation}","Table III").replace("Table~\\ref{tab:expN}","Table IV").replace("Table~\\ref{tab:temporal}","Table V")
    t=t.replace("Fig.~","Fig. ").replace("Section~","Section ")
    t=t.replace("``","“").replace("''","”").replace("---","—").replace("--","–").replace("\\,"," ").replace("\\%","%").replace("~"," ").replace("\\ "," ")
    t=t.replace('\\"u',"ü").replace("\\c{c}","ç").replace("\\'e","é").replace("\\'o","ó").replace("Dr.\\","Dr.").replace("{\\i}","ı")
    t=t.replace("\\quad ","    ")
    t=re.sub(r"\s+"," ",t).strip()
    assert "\\" not in t, t[:200]
    return t
blocks=[]
lines=body.split("\n"); i=0
para=[]
def flush():
    global para
    if para: blocks.append({"t":"p","x":inline(" ".join(para))}); para=[]
while i<len(lines):
    L=lines[i].strip()
    if L.startswith("\\begin{abstract}"):
        j=lines.index("\\end{abstract}",i); blocks.append({"t":"abstract","x":inline(" ".join(lines[i+1:j]))}); i=j+1; continue
    if L.startswith("\\begin{IEEEkeywords}"):
        blocks.append({"t":"keywords","x":inline(lines[i+1])}); i+=3; continue
    if L.startswith("\\section*{"):
        flush(); blocks.append({"t":"h1","x":re.match(r"\\section\*\{(.*)\}",L).group(1)}); i+=1; continue
    if L.startswith("\\section{"):
        flush(); blocks.append({"t":"h1","x":re.match(r"\\section\{(.*)\}",L).group(1)}); i+=1; continue
    if L.startswith("\\subsection{"):
        flush(); blocks.append({"t":"h2","x":re.match(r"\\subsection\{(.*?)\}",L).group(1)}); i+=1; continue
    if L.startswith("\\begin{itemize}"):
        flush(); j=i+1
        while not lines[j].strip().startswith("\\end{itemize}"):
            blocks.append({"t":"bul","x":inline(lines[j].strip()[len("\\item "):])}); j+=1
        i=j+1; continue
    if L.startswith("\\begin{figure"):
        flush(); j=i
        while not lines[j].strip().startswith("\\end{figure"): j+=1
        chunk="\n".join(lines[i:j]); cap=re.search(r"\\caption\{(.*)\}\n\\label",chunk,re.S).group(1)
        wide=L.startswith("\\begin{figure*}")
        blocks.append({"t":"fig","wide":wide,"file":"fig_results.png" if wide else "fig_pipeline.png","cap":("Fig. 2. " if wide else "Fig. 1. ")+inline(cap)})
        i=j+1; continue
    if L.startswith("\\begin{table"):
        flush(); j=i
        while not lines[j].strip().startswith("\\end{table"): j+=1
        chunk="\n".join(lines[i:j]); cap=re.search(r"\\caption\{(.*?)\}\n",chunk).group(1)
        lab=re.search(r"\\label\{(.*?)\}",chunk).group(1); roman={"tab:main":"I","tab:modal":"II","tab:ablation":"III","tab:expN":"IV","tab:temporal":"V"}[lab]
        rows=[];bold=[];rule=[]
        for r in chunk.split("\n"):
            r=r.strip()
            if r=="\\midrule": rule.append(len(rows)-1); continue
            if r.endswith("\\\\") and "&" in r:
                cells=[c.strip() for c in r[:-2].split("&")]
                if cells[0]=="" : cells[0]="Model"
                if "multicolumn" in r: continue
                b=any("\\textbf" in c for c in cells)
                cells=[inline(re.sub(r"\\textbf\{([^}]*)\}",r"\1",c)) for c in cells]
                cells=[c.replace("**","") for c in cells]
                if b: bold.append(len(rows))
                rows.append(cells)
        if lab=="tab:modal":
            rows[0]=["Model","A val","A test","B val","B test"]
        blocks.append({"t":"table","cap":f"TABLE {roman}. "+inline(cap),"rows":rows,"bold":bold,"rule":rule})
        i=j+1; continue
    if L=="" : flush(); i+=1; continue
    para.append(L); i+=1
flush()
bib=[]
from_bib=refs["bib"]
for k in order:
    bib.append(inline(from_bib[k]))
json.dump({"title":inline(title),"blocks":blocks,"refs":bib},open("blocks.json","w"),ensure_ascii=False,indent=0)
print(len(blocks),"blocks;",sum(b['t']=='table' for b in blocks),"tables")
for b in blocks[:3]: print(b["t"], str(b.get("x",""))[:120])
