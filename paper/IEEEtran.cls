% Minimal local stand-in for IEEEtran.cls, used only to compile a preview offline.
% On Overleaf (or any full TeX Live), DELETE this file: the real IEEEtran class is used instead.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{IEEEtran}[2026/12/10 local preview stand-in]
\DeclareOption*{}
\ProcessOptions\relax
\LoadClass[10pt,twocolumn,letterpaper]{article}
\RequirePackage[letterpaper,top=0.75in,bottom=1in,left=0.625in,right=0.625in,columnsep=0.25in]{geometry}
\RequirePackage{mathptmx}
\RequirePackage[T1]{fontenc}
\RequirePackage{titlesec}
\renewcommand\thesection{\Roman{section}}
\renewcommand\thesubsection{\Alph{subsection}}
\titleformat{\section}{\centering\normalfont\scshape}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalfont\itshape}{\thesubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{8pt}{4pt}
\titlespacing*{\subsection}{0pt}{6pt}{3pt}
\newcommand{\IEEEauthorblockN}[1]{{\normalsize #1}\\}
\newcommand{\IEEEauthorblockA}[1]{{\footnotesize\itshape #1}}
\newenvironment{IEEEkeywords}{\par\noindent\small\bfseries\itshape Index Terms---\normalfont\bfseries}{\par}
\renewenvironment{abstract}{\par\noindent\small\bfseries\itshape Abstract---\normalfont\bfseries}{\par}
\renewcommand\maketitle{\twocolumn[{\centering{\fontsize{22}{26}\selectfont\@title\par}\vspace{10pt}{\@author\par}\vspace{14pt}}]}
\setlength{\parindent}{1em}
\newcommand{\IEEEPARstart}[2]{#1#2}
