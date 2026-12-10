# Interview Coach: predicting job-interview impressions from short videos

MSc Deep Learning course project, Palestine Ahliya University (supervisor: Dr. Haitham Hijazi).
Author: Ismail Zamareh.

From a 15-second video of a person speaking to the camera, the model predicts how strongly viewers
would invite the person to a job interview (the `interview` score of ChaLearn First Impressions V2).
It uses frozen pretrained encoders for the face, the full frame, the voice and the speech content,
one ridge regressor per modality, and a non-negative linear stacker. A live camera demo turns the
model into a practice tool.

The intended use is interview **practice and feedback**, not hiring decisions (see *Limitations*).

- Paper (IEEE conference format): [`paper/paper.pdf`](paper/paper.pdf), Word version [`paper/paper.docx`](paper/paper.docx)
- Full research report with every stage, setting and table: [`paper/full_report/full_report.pdf`](paper/full_report/full_report.pdf)
- Research plan and decision log (Arabic): [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md), run log: [`logs/run_log.md`](logs/run_log.md)
- How to obtain the data: [`DATA.md`](DATA.md)

## Main results

Official ChaLearn test set (protocol A, the challenge split), `interview` score, 1 − MAE (higher is better).
The final model was chosen on the validation set before the test set was opened, and the test set was used once.

| System | Test 1 − MAE |
|---|---|
| Challenge "prior" (mean) | 0.8817 |
| Challenge baseline (2017) | 0.9162 |
| Kaya et al. 2017, challenge winner (audio + face + scene) | 0.9209 |
| Gan et al. 2023, CLIP, visual only (best later result we found) | 0.9256 |
| **Ours: stacking of face, scene, voice and text models** | **0.9264** (95% CI 0.9238–0.9289) |
| **Ours: stacking + temporal attention model** | **0.9270** (95% CI 0.9244–0.9295) |

Person-level split (protocol B, no person in both training and test): stacking 0.9221, with the temporal model 0.9223.

**Where the margin comes from.** With the same encoders and recipe, a stack of face and scene features
alone scores 0.9222. Adding the voice (WavLM + eGeMAPS) raises it to 0.9264, a paired gain of
+0.0042 [0.0030, 0.0055] (protocol B: +0.0052 [0.0034, 0.0070]). Text adds nothing once vision and
voice are present. See `results/09_modality_ablation.csv`.

**Time inside a clip.** A temporal attention model with four position encodings (none, Swin-style table,
RoPE, and a Fourier-series bias after Al Shamsi et al., NeurIPS 2026) gave validation scores of
0.9203–0.9215, within seed variation. The Fourier-series bias matched the learned table with half the parameters.

Single modalities on the official test set: face (CLIP ViT-L/14) 0.9207, scene 0.9176, WavLM 0.9047,
eGeMAPS 0.8956, text (Whisper + mpnet) 0.8863.

Earlier face-only stage (person-level test set): face-behaviour ridge 0.8947, CNN from scratch 0.8877,
frozen MobileNetV2 0.8914, CLIP ViT-B/32 + behaviour 0.9113.

## Repository layout

```
notebooks/        01–08, course lab format (explanations in Arabic, English terms)
src/icoach/       feature extraction, fusion, temporal model, ablation
app/              live camera demo, scorer, demo model training, demo check
data/split.csv    person-level split (clip name, YouTube id, part); no labels
results/          all result tables (CSV)
figures/          all figures
paper/            paper (PDF, Word, LaTeX, Overleaf zip), build scripts, full report
logs/run_log.md   dated log of every run and decision
```

| # | Notebook | Content |
|---|---|---|
| 01 | `01_data_and_faces` | Download, labels, leakage count, face crops and face-behaviour features |
| 02 | `02_baseline_face_features` | Person-level split; mean, ridge and Keras MLP baselines; leakage check |
| 03 | `03_image_models` | CNN from scratch, frozen MobileNetV2, fine-tuning; leakage check |
| 04 | `04_improving_deep_models` | Clip-level features, fusion, regularised fine-tuning, bootstrap |
| 05 | `05_stronger_features_and_fairness` | CLIP and DINOv2 features; BatchNorm; probes and group errors |
| 06 | `06_audio_text_scene_features` | Presentation of the multimodal extraction (run from Terminal) |
| 07 | `07_multimodal_fusion` | Per-modality ridge, early fusion, stacking, MLP recipes, official test |
| 08 | `08_spectral_temporal` | Temporal attention model and position encodings; added to the stack |

Images showing people from the dataset were removed from the notebook outputs in this repository.

## How to run

Tested on macOS (Apple silicon) with Python 3.12. Notebooks 01–05 also run on Google Colab.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-mac.txt
```

1. **Data.** Obtain ChaLearn First Impressions V2 as described in `DATA.md`, then run notebook 01.
   The Kaggle token is read without being saved (`read -s KAGGLE_API_TOKEN` in Terminal, or Colab Secrets).
2. **Features.** `caffeinate -i python -m src.icoach.run_step6 --workers 6`
   (about 4 hours on an M1-series MacBook Pro; resumable every 500 clips). See `RUN_STEP6.md`.
3. **Models.** Run notebooks 07 and 08, then `python src/icoach/ablation_modalities.py`.
4. **Demo.** `python -m app.train_demo_models`, then `python -m app.live_demo`
   (or double-click `Interview Coach.command`). `python -m app.check_demo` compares the demo's
   features with the research pipeline on test clips.

## Limitations

- The labels are crowd impressions of English-speaking YouTube vloggers, not hiring outcomes.
- The official split shares people between training and test; protocol B removes this.
- The labels contain documented perception biases, and lighting and image quality affect the scores.
  The model must not be used to screen or rank real applicants.
- Predictions are compressed towards the mean, so the demo reports percentiles.
- The model has not been tested on Arabic speakers; no public Arabic dataset of this kind exists yet.

## Data and licence

Videos, face images, labels and extracted features are **not** included; they are covered by the
ChaLearn terms (see `DATA.md`). The code is released under the Apache License 2.0 (`LICENSE`).

## Citation

If you use this code, please cite it as described in [`CITATION.cff`](CITATION.cff).
