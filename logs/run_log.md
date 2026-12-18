# Run log — Interview Coach

### 2026-11-24
- Data: ChaLearn First Impressions V2 from Kaggle (muhammadwaqas786/first-impressions); validation labels opened with the key published by ChaLearn; test labels opened too.
- Notebook 01 on Colab (CPU): 10,000 clips (6,000 train / 2,000 val / 2,000 test). 1,894 of 3,060 YouTube videos appear in more than one official split.
- Face crops (8 per clip, 224x224) and face features (head pose, 52 MediaPipe blendshapes, face size and position; mean, std, motion over 16 frames) saved in 20 shards. Zero errors; face found in 99.4% of frames.
- First 4 shards took 60 min each (frame seeking); read_frames changed to read the video once (same frames); remaining shards about 17 min each.

### 2026-11-25
- Notebooks rewritten in the course lab style (Step X.Y, what and why, key lines, expected output, questions), explanations in Arabic with English terms.
- Notebook 02 (baseline on face features) written and tested on 4,500 clips (9 of 20 shards): person-level split 70/15/15 by youtube_id; mean predictor MAE 0.124; Ridge MAE 0.105, R2 0.24, r 0.50; Keras MLP MAE 0.108, R2 0.22. Random clip split gives slightly better Ridge scores (R2 0.26), 91% of its test clips belong to people seen in training. Full run on Colab pending.
- Notebook 02 run on Colab (10,000 clips; split 6,939 / 1,533 / 1,528): mean MAE 0.122; Ridge (alpha 100) MAE 0.105, R2 0.230, r 0.485; Keras MLP MAE 0.107, R2 0.215, r 0.469. Leakage check with Ridge: random clip split R2 0.234 vs 0.230 by person (91% of random-split test clips belong to seen people): small effect for behaviour features.
- Notebook 03 (image models, Keras): A CNN from scratch, B MobileNetV2 frozen, C fine-tuned (last 30 layers, lr 1e-4); 8 face crops per clip at 96x96, clip score = mean of its frames; leakage check repeats B on a random clip split; final comparison with notebook 02. Pipeline tested on synthetic images; real run on Colab T4 pending.
- Notebook 03 run on Colab T4 (test, 1,528 clips): A scratch CNN MAE 0.112, R2 0.122, r 0.367; B frozen MobileNetV2 MAE 0.109, R2 0.165, r 0.408; C fine-tuned MAE 0.110, R2 0.164, r 0.417. Strong overfitting (C train MAE 0.05 vs val 0.11). Leakage check with B: random clip split R2 0.190 vs 0.165 by person (88% seen people), larger than for Ridge.

### 2026-11-26
- Notebook 04 (improving deep models): D clip-level frozen MobileNetV2 embeddings (160 px, mean of 8 frames) + Ridge / MLP; E fusion of behaviour features + PCA(128) embeddings; F fine-tuning with stronger augmentation, 10 unfrozen layers, lr 1e-5, dropout 0.5; paired bootstrap of MAE gain vs Ridge; final table all_results_final.csv. Tested on synthetic data; Colab run pending.
- Notebook 04 run on Colab T4 (test, 1,528 clips). Ridge (behaviour) MAE 0.1053, R2 0.230, r 0.485.
  D1 Ridge on clip-level MobileNetV2-160 embeddings: MAE 0.1062, R2 0.187, r 0.436 (alpha 10000). D2 MLP: MAE 0.1068, R2 0.179, r 0.442.
  E1 Ridge on fusion (behaviour + PCA-128 embeddings, 73% variance): MAE 0.0984, R2 0.309, r 0.561 (alpha 1000). E2 MLP on fusion: MAE 0.0978, R2 0.317, r 0.563.
  F regularized fine-tuning (augmentation incl. brightness/contrast, 10 layers, lr 1e-5, dropout 0.5): MAE 0.1074, R2 0.182, r 0.429; train and validation curves no longer diverge.
  Paired bootstrap (2,000) MAE gain vs Ridge: fusion Ridge +0.0069 [0.0046, 0.0092], fusion MLP +0.0075 [0.0052, 0.0098]; D1, D2, F no clear difference.
- Notebook 05 (stronger features, BatchNorm fix, what the model sees): CLIP ViT-B/32 and DINOv2-small clip-level embeddings, alone and fused with behaviour features (PCA 128), plus all three; G fine-tuning with BatchNorm updated in the unfrozen layers (20 layers, lr 1e-5); CLIP zero-shot probes (smiling, looking at camera, lighting, image quality, apparent age, apparent gender, makeup) correlated with true scores and best-model predictions, group error and bias by median split, appearance-only Ridge; bootstrap against Ridge and against MobileNetV2 fusion. Keras runs on the PyTorch backend in this notebook because TensorFlow and PyTorch crashed together in testing. Tested on synthetic data with tiny random CLIP/DINOv2; Colab run pending.

### 2026-12-06 to 2026-12-08
- Notebook 05 run on Colab T4 (results files dated 2026-12-06/08; the notebook on Drive was saved without outputs).
  H1 Ridge on CLIP ViT-B/32 features: MAE 0.0899, R2 0.420, r 0.648. H2 fusion with CLIP: MAE 0.0887 (1-MAE 0.9113), R2 0.439, r 0.664.
  H1 DINOv2-small: MAE 0.1000, R2 0.295; H2 fusion with DINOv2: MAE 0.0958, R2 0.362. H3 fusion with all three: MAE 0.0900, R2 0.418.
  G fine-tuning with BatchNorm updated: MAE 0.1086, R2 0.171 (no gain over F or B).
  Bootstrap vs Ridge (behaviour): fusion CLIP +0.0167 [0.0138, 0.0195]; vs MobileNetV2 fusion: +0.0097 [0.0075, 0.0122].
  CLIP probes, correlation with true score / with best-model prediction: looking at camera 0.38/0.51, well lit 0.39/0.55, high quality 0.29/0.30, makeup 0.13/0.22, apparent female 0.10/0.19, young 0.04/0.15, smiling 0.05/0.05.
  Appearance and image-condition probes only (lighting, quality, age, gender, makeup): R2 0.149. Group bias of best model within +/-0.016; MAE higher for lower-quality images (0.092 vs 0.085) and for clips CLIP rates as more female (0.095 vs 0.083).

### 2026-12-09
- Decision: add audio (openSMILE eGeMAPS, WavLM), speech text (transcripts + Sentence-Transformers), full-scene and face CLIP ViT-L/14 features, and evaluate on the official ChaLearn split as well, aiming above the CVPR 2017 winner (1-MAE 0.9209 on the official test set).
- Decision: heavy extraction (step 6) runs on the local Mac in Terminal (resumable every 500 clips); Colab notebooks are kept for presenting the code.
- Project folder prepared for GitHub: README.md, RESEARCH_PLAN.md, DATA.md, RUN_STEP6.md, .gitignore (no videos, labels, crops or features), results/, figures/, data/split.csv, executed notebooks 01-05.
- src/icoach/multimodal.py and run_step6.py written; tested end to end on synthetic videos with tiny random models (CPU workers in separate processes; openSMILE must load before MediaPipe in a worker).
- 2026-12-09 19:25: multimodal.py v2 (16 face frames + 16 voice pieces in time order, v2_shard_*). temporal.py (experiment M) + synthetic test. Plan updated (6.1).
- 2026-12-09 20:10: Kaggle copy has no transcripts -> Whisper small.en added inside run (text saved per v2 shard). Old-format shard_000/001 (made before v2) to be ignored.
- 2026-12-10 09:30: pre-registered final-model rule for notebook 07 (best on A-val; test opened once).
- 2026-12-10 10:30: notebook 07 executed. Official test stacking 0.9264 [0.9238,0.9289] vs winner 0.9209; person split 0.9221. Notebook 06 (presentation) written. README + plan updated.
- 2026-12-10 11:50: experiment M modes (3 seeds, A-val): none 0.9215, table 0.9214, spectral 0.9208, spectral+fft 0.9205, rope 0.9203. Notebook 08 stacking step running.
- 2026-12-10 12:10: notebook 08 done. Modes tie on val. Temporal model (no position) added to stacking (val 0.9253->0.9256): official test 0.9264->0.9270 [0.9244,0.9295]; person 0.9221->0.9223. Notebooks 06/07/08 + results uploaded to Drive.
- 2026-12-10 21:15: decision: Arabic only in limitations/future work; Arabic first-impressions dataset = future paper.
- 2026-12-10 21:35: live camera demo written (app/live_demo.py, app/scorer.py, models/demo_models.npz). Tested in workspace with a video file and fake encoders; real run pending on Mac.
- 2026-12-10 21:40: added 'Interview Coach.command' (double-click launcher for the demo).
- 2026-12-10 21:45: demo: clear message when macOS blocks the camera.
- 2026-12-10 22:10: app.check_demo on 40 random official-test clips: features identical to step 6 (cosine 1.000 face/scene/voice); demo vs labels 1-MAE 0.9160, Pearson r 0.766 (small sample). Predictions pulled toward the mean (low labels over-predicted, high under-predicted).
- 2026-12-10 23:00: paper draft v1 (IEEE, 4 pages + refs) in paper/. Corrected citation: spectral facial-dynamics paper is F. Li 2022 (arXiv:2209.04148), not 'Song et al.'.
- 2026-12-10 22:40: paper v2 (PDF + Word from one source). All 26 references checked online. Found Gan et al. 2023: interview 0.9256 (visual only) -> claim limited to beating the 2017 winner. Mean predictor 0.8817 equals the challenge 'prior' (sanity check). Fixed: faces found 15.91/16 (all clips), refit-on-train+val wording, hardware wording, temporal-in-stack = one seed. v1 moved to archive/paper_v1.
- 2026-12-10 23:05: paper v3. Acknowledgment section removed (AI-use disclosure given orally to the supervisor). Post-hoc modality ablation (src/icoach/ablation_modalities.py -> results/09_modality_ablation.csv, same recipe, not used for selection): A test face only 0.9207, vision (face+scene) 0.9222, vision+voice 0.9264, full 0.9264; adding voice to vision +0.0042 [0.0030, 0.0055]; B +0.0052 [0.0034, 0.0070]; text adds 0.0000. Claim reworded: our 0.9264/0.9270 are above Gan et al. 2023 (0.9256, visual only), margin untestable without their predictions; margin explained by the voice. New title. Method text corrected: the FFT branch exists only in the 'spectral+fft' variant. Search for higher published interview scores: none found (two 2025 papers by Wang et al. could not be opened).
- 2026-12-10 23:05: full research report (paper/full_report/, PDF 19 pp + Word) covering all stages 01-08, settings, all result tables, ablation, probes, group errors, demo, reproducibility.

## 2026-12-18 — v7: Ismail's humanized wording applied
- Source: paper_Humaniz.docx (Ismail's own rewording of v6). Text taken as written, into paper_body.tex (apply_humanized.py), so the IEEE layout is rebuilt from the template.
- Only corrections made to his text (meaning/accuracy): "stratified by video" -> grouped by video; "previous work in this challenge"/"proposed above" -> built earlier in this project; FFT branch belongs to the Fourier-series bias only; broken sentence "15-second The order"; "stacking neural net" -> stacking network, restored "on this small sample"; "best score of the visual models" -> best published visual-only result; "outperform(ed)" Gan -> "above" (not significant); "substantially" -> significantly; "for convenience" -> for completeness; "percentiles only" -> percentiles; restored "As a check of our evaluation code"; Fig. 1 caption "person-grouped out-of-fold predictions"; garbled last sentence of label-probe paragraph and of the ablation paragraph restored to their meaning; typo "initialisied".
- All numbers checked identical to v6. Paper is now 7 pages (text ~260 words longer). v6 kept in archive/paper_v6_2026-12-18/.

## 2026-12-18 — web demo with coach report and WhatsApp
- New app/web_demo.py (Flask page, same camera/model pipeline as live_demo), app/coach.py (indicators, analysis,
  bilingual recommendations; thresholds unchanged from live_demo), app/report_card.py (report picture with the
  participant's photo at the weakest and the strongest moment), app/static/index.html.
- WhatsApp: wa.me link with the message ready; the report picture is copied to the macOS clipboard (Cmd+V in the chat).
  Nothing is saved or sent without the consent box. Sessions in app/sessions/ (git-ignored).
- Tested in a container with --fake models and a test video; real camera test on the Mac by Ismail.

## 2026-12-18 (afternoon) — web demo v2
- Record-then-analyse: the browser records (camera only after Start, full screen, 3-2-1 countdown, 20-90 s),
  app/analyze_video.py runs the live-demo pipeline over the recording, report as PNG and PDF.
- Name and phone required. WhatsApp only in local mode; --public = download only, recording deleted after analysis,
  name/phone/score kept in app/sessions/participants.csv. Font Tajawal for page and report. No LLM.
- Tested in a container with --fake models and Chrome's fake camera.
