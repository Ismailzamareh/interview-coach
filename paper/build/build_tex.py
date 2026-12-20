import re
BIB = {
"ponce2016": r"V.~Ponce-L\'opez, B.~Chen, M.~Oliu, C.~Corneanu, A.~Clap\'es, I.~Guyon, X.~Bar\'o, H.~J. Escalante, and S.~Escalera, ``ChaLearn LAP 2016: First round challenge on first impressions---dataset and results,'' in \emph{Computer Vision -- ECCV 2016 Workshops}, LNCS, vol.~9915, 2016, pp.~400--418.",
"escalante2017ijcnn": r"H.~J. Escalante \emph{et al.}, ``Design of an explainable machine learning challenge for video interviews,'' in \emph{Proc. Int. Joint Conf. Neural Networks (IJCNN)}, 2017, pp.~3688--3695.",
"escalante2022": r"H.~J. Escalante \emph{et al.}, ``Modeling, recognizing, and explaining apparent personality from videos,'' \emph{IEEE Trans. Affective Computing}, vol.~13, no.~2, pp.~894--911, 2022.",
"kaya2017": r"H.~Kaya, F.~G\"urp{\i}nar, and A.~A. Salah, ``Multi-modal score fusion and decision trees for explainable automatic job candidate screening from video CVs,'' in \emph{Proc. IEEE Conf. Computer Vision and Pattern Recognition Workshops (CVPRW)}, 2017, pp.~1651--1659.",
"alshamsi2026": r"A.~Al~Shamsi, A.~Alghfeli, C.~Lin, and H.~Yin, ``A dual-domain vision transformer with spectral positional bias,'' in \emph{Advances in Neural Information Processing Systems (NeurIPS)}, 2026.",
"gucluturk2018": r"Y.~G\"u\c{c}l\"ut\"urk, U.~G\"u\c{c}l\"u, X.~Bar\'o, H.~J. Escalante, I.~Guyon, S.~Escalera, M.~A.~J. van~Gerven, and R.~van~Lier, ``Multimodal first impression analysis with deep residual networks,'' \emph{IEEE Trans. Affective Computing}, vol.~9, no.~3, pp.~316--329, 2018.",
"li2022": r"F.~Li, ``Domain-specific learning of multi-scale facial dynamics for apparent personality traits prediction,'' arXiv:2209.04148, 2022.",
"barrick2010": r"M.~R. Barrick, B.~W. Swider, and G.~L. Stewart, ``Initial evaluations in the interview: Relationships with subsequent interviewer evaluations and employment offers,'' \emph{J. Appl. Psychol.}, vol.~95, no.~6, pp.~1163--1172, 2010.",
"swider2016": r"B.~W. Swider, M.~R. Barrick, and T.~B. Harris, ``Initial impressions: What they are, what they are not, and how they influence structured interview outcomes,'' \emph{J. Appl. Psychol.}, vol.~101, no.~5, pp.~625--638, 2016.",
"lukacik2022": r"E.-R. Lukacik, J.~S. Bourdage, and N.~Roulin, ``Into the void: A conceptual model and research agenda for the design and use of asynchronous video interviews,'' \emph{Human Resource Management Review}, vol.~32, no.~1, art.~100789, 2022.",
"gan2023": r"P.~Z. Gan, A.~Sowmya, and G.~Mohammadi, ``CLIP-based model for effective and explainable apparent personality perception,'' in \emph{Proc. 1st Int. Workshop on Multimodal and Responsible Affective Computing (MRAC '23)}, 2023, pp.~29--37.",
"kang2026": r"C.~Kang \emph{et al.}, ``Perception or prejudice: Can MLLMs go beyond first impressions of personality?'' arXiv:2605.22109, 2026.",
"li2025avi": r"J.~Li, Y.~Wang, W.~Qian, J.~Hu, Z.~Hu, R.~Hong, and M.~Wang, ``Listening to the unspoken: Exploring `365' aspects of multimodal interview performance assessment,'' in \emph{Proc. 33rd ACM Int. Conf. Multimedia (MM)}, 2025; arXiv:2507.22676.",
"zhang2026avi": r"T.~Zhang, J.~Shang, A.~Koutsoumpis, Y.~Zong, R.~E. de~Vries, and W.~Zheng, ``AVI-Personality: A trait-activated multimodal dataset for personality and competency assessment in asynchronous video interviews,'' arXiv:2608.25316, 2026.",
"alshubaily2026": r"N.~Alshubaily, E.~O'Hara, T.~Guha, and A.~Vinciarelli, ``The role of language understanding in speech-based multimodal automatic personality perception,'' in \emph{Proc. 28th ACM Int. Conf. Multimodal Interaction (ICMI)}, 2026, pp.~496--505.",
"jacques2021": r"J.~C.~S. Jacques~Junior, A.~Lapedriza, C.~Palmero, X.~Bar\'o, and S.~Escalera, ``Person perception biases exposed: Revisiting the first impressions dataset,'' in \emph{Proc. IEEE/CVF Winter Conf. Applications of Computer Vision Workshops (WACVW)}, 2021, pp.~13--21.",
"fabris2025": r"A.~Fabris, N.~Baranowska, M.~J. Dennis, D.~Graus, P.~Hacker, J.~Saldivar, F.~Zuiderveen~Borgesius, and A.~J. Biega, ``Fairness and bias in algorithmic hiring: A multidisciplinary survey,'' \emph{ACM Trans. Intelligent Systems and Technology}, vol.~16, no.~1, art.~16, pp.~16:1--16:54, 2025.",
"liu2021swin": r"Z.~Liu, Y.~Lin, Y.~Cao, H.~Hu, Y.~Wei, Z.~Zhang, S.~Lin, and B.~Guo, ``Swin Transformer: Hierarchical vision transformer using shifted windows,'' in \emph{Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)}, 2021, pp.~10012--10022.",
"su2024rope": r"J.~Su, M.~Ahmed, Y.~Lu, S.~Pan, W.~Bo, and Y.~Liu, ``RoFormer: Enhanced transformer with rotary position embedding,'' \emph{Neurocomputing}, vol.~568, art.~127063, 2024.",
"lugaresi2019": r"C.~Lugaresi \emph{et al.}, ``MediaPipe: A framework for building perception pipelines,'' arXiv:1906.08172, 2019.",
"radford2021clip": r"A.~Radford \emph{et al.}, ``Learning transferable visual models from natural language supervision,'' in \emph{Proc. 38th Int. Conf. Machine Learning (ICML)}, PMLR, vol.~139, 2021, pp.~8748--8763.",
"chen2022wavlm": r"S.~Chen \emph{et al.}, ``WavLM: Large-scale self-supervised pre-training for full stack speech processing,'' \emph{IEEE J. Sel. Topics Signal Process.}, vol.~16, no.~6, pp.~1505--1518, 2022.",
"eyben2016": r"F.~Eyben \emph{et al.}, ``The Geneva minimalistic acoustic parameter set (GeMAPS) for voice research and affective computing,'' \emph{IEEE Trans. Affective Computing}, vol.~7, no.~2, pp.~190--202, 2016.",
"radford2023whisper": r"A.~Radford, J.~W. Kim, T.~Xu, G.~Brockman, C.~McLeavey, and I.~Sutskever, ``Robust speech recognition via large-scale weak supervision,'' in \emph{Proc. 40th Int. Conf. Machine Learning (ICML)}, PMLR, vol.~202, 2023, pp.~28492--28518.",
"reimers2019": r"N.~Reimers and I.~Gurevych, ``Sentence-BERT: Sentence embeddings using Siamese BERT-networks,'' in \emph{Proc. EMNLP-IJCNLP}, 2019, pp.~3982--3992.",
"sandler2018": r"M.~Sandler, A.~Howard, M.~Zhu, A.~Zhmoginov, and L.-C. Chen, ``MobileNetV2: Inverted residuals and linear bottlenecks,'' in \emph{Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)}, 2018, pp.~4510--4520.",
"wolpert1992": r"D.~H. Wolpert, ``Stacked generalization,'' \emph{Neural Networks}, vol.~5, no.~2, pp.~241--259, 1992.",
"kingma2015": r"D.~P. Kingma and J.~Ba, ``Adam: A method for stochastic optimization,'' in \emph{Proc. Int. Conf. Learning Representations (ICLR)}, 2015.",
"loshchilov2019": r"I.~Loshchilov and F.~Hutter, ``Decoupled weight decay regularization,'' in \emph{Proc. Int. Conf. Learning Representations (ICLR)}, 2019.",
}
s=open("paper_body.tex").read()
s=s.replace("%TIKZ%",open("tikz_block.tex").read())
body=s[s.index("\\begin{document}"):]
order=[]
for m in re.finditer(r"\\cite\{([^}]*)\}",body):
    for k in m.group(1).split(","):
        k=k.strip()
        if k not in order: order.append(k)
missing=[k for k in order if k not in BIB]; unused=[k for k in BIB if k not in order]
assert not missing, missing
print("refs:",len(order),"unused:",unused)
bib="\\begin{thebibliography}{99}\n\\footnotesize\n"+"\n\n".join(f"\\bibitem{{{k}}}\n{BIB[k]}" for k in order)+"\n\\end{thebibliography}"
s=s.replace("%BIB%",bib)
open("paper.tex","w").write(s)
import json; json.dump({"order":order,"bib":BIB},open("refs.json","w"))
