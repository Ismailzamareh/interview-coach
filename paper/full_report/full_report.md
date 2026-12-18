---
title: "Predicting Job-Interview Impressions from Face, Scene and Voice with Frozen Foundation Encoders and Linear Stacking"
subtitle: "Full research report (extended version of the conference paper)"
author: "Ismail Zamareh"
date: "MSc in AI and Data Analytics, Palestine Ahliya University, Bethlehem, Palestine · ismail.zamareh@gmail.com · December 2026"
---

# About this report

This report documents the Interview Coach project in full. The conference paper is a shortened version of it that keeps only the main comparison, whereas here we describe every stage of the work, including the face-only models built first, the settings, the intermediate results, the checks we ran and the decisions we took along the way. We intend it as the reference for later work, such as a journal version, a thesis chapter, the poster, or a follow-up study with Arabic speakers.

All numbers in this report come from the result files in the project repository, <https://github.com/Ismailzamareh/interview-coach> (`results/`), and from the run log (`logs/run_log.md`). Unless stated otherwise, scores are given as 1 − MAE on the interview label, the metric of the ChaLearn challenge, where higher is better.

# Abstract

Video interviews and video CVs are now common in recruitment, yet candidates receive little feedback on the first impression they make. We study whether frozen pretrained encoders, combined with simple linear models, can predict the "invite for interview" score of the ChaLearn First Impressions V2 dataset more accurately than the system that won the CVPR 2017 challenge and the systems published since. The work proceeded in four stages. In the first, we used the face only, under a split grouped by person: hand-crafted face behaviour features, a CNN trained from scratch, MobileNetV2 used frozen and fine-tuned, and frozen CLIP and DINOv2 embeddings. The best face-only model reached 0.9113. In the second stage, we added the full frame, the voice and the speech content. For each 15-second clip we extracted face and full-frame embeddings with CLIP ViT-L/14, voice embeddings with WavLM, the 88 eGeMAPS prosodic descriptors, and a sentence embedding of a Whisper transcript. A ridge regressor was fitted per modality, and a non-negative linear stacker combined them using out-of-fold predictions grouped by person. The final model was fixed on the validation set before the test set was used, and the test set was used once. On the official test set the stacker reached 0.9264 (95% bootstrap interval 0.9238–0.9289), compared with 0.9209 for the 2017 winner (one-sided bootstrap test, p < 0.001) and 0.9256 for the best later result we found (Gan et al., visual features only; difference not significant). In the third stage we added a small temporal attention model and compared four ways of encoding time inside it, one of them a Fourier-series bias adapted from recent work on vision transformers. The four encodings gave results within seed variation, and adding the temporal model to the stack raised the official test score to 0.9270. In a modality ablation, the stacker scores 0.9222 with face and scene features alone, and the voice features add 0.0042 to this (paired interval 0.0030–0.0055, p < 0.001). In a fourth, pre-registered stage we added the visual features of Gan et al. (CLIP similarities to 1,608 personality adjectives, re-extracted at 336 px) and predictions of the five trait labels to the stack. The model chosen on validation reached 0.9280 (0.9255–0.9305) on the official test set, significantly above the published 0.9256 of Gan et al. (p = 0.029) and 0.0036 above our re-implementation of their system on the same clips (paired p < 0.001). Because 1,781 of the 2,000 official test clips come from YouTube videos that also appear in the training or validation data, we repeat all experiments on a split grouped by video. There the stacker scores 0.9221, and the additions of the fourth stage bring no further gain. We analyse the errors and the cues the labels reward, and describe a live practice demo built on the model.

**Keywords:** first impressions, apparent personality, job interview, multimodal fusion, stacking, CLIP, WavLM, Whisper, data leakage, position encoding.

# 1. Introduction

## 1.1 Significance of the study

First impressions carry considerable weight in employment interviews. Barrick et al. [@barrick2010] followed structured interviews in which the first minutes were used for rapport building: candidates who made a better initial impression received higher ratings from the interviewer at the end (r = 0.42) and more internship offers (r = 0.22), and the effect reached beyond simple liking. Swider et al. [@swider2016] later showed that these early impressions colour the ratings of answers to structured, job-related questions, more strongly for the questions asked early in the interview.

The setting in which candidates make that first impression is also changing. Many employers now use asynchronous video interviews, in which applicants record answers to set questions with no interviewer present [@lukacik2022]. In this format applicants have little chance to see how they come across, and the practice tools available to them seldom report how accurately they judge nonverbal cues such as the face, the voice or the lighting.

The study addresses this gap from the candidate's side. It does not aim to rate or select applicants; it aims to give a person who is preparing for an interview an estimate of how unfamiliar viewers would rate a short self-presentation, from a model whose accuracy is measured openly on a public benchmark, together with feedback on cues the speaker can change. Students preparing for their first applications are the intended users.

## 1.2 The benchmark

The ChaLearn First Impressions V2 dataset [@ponce2016; @escalante2017ijcnn; @escalante2022] contains 10,000 labelled clips of about 15 s, each with an "interview" score that reflects how strongly annotators would invite the person to a job interview. The CVPR 2017 challenge on this variable was won by Kaya et al. [@kaya2017], who fused audio, face and scene features with stacked decision trees and obtained 1 − MAE = 0.9209 on the official test set. Since 2017, large pretrained encoders for images, speech and text have become freely available, and the best later result we found on the interview variable, 0.9256, uses CLIP features of video frames [@gan2023].

## 1.3 Research questions

- **RQ1.** Can frozen, general-purpose pretrained encoders combined with linear models predict the interview score more accurately than the 2017 winner and later published systems?
- **RQ2.** How much of any gain survives when no person is shared between training and test data?
- **RQ3.** Which modalities carry the information, and what does each add to the others?
- **RQ4.** Do the training recipes taught in our course (Adam, MSE, dropout, early stopping, transfer learning) differ from more recent ones (AdamW, cosine decay, Huber loss) on this task?
- **RQ5.** Does the order of moments inside a clip add information, and does a Fourier-series position bias [@alshamsi2026] help compared with other position encodings?

## 1.4 Contributions

- A comparison with the challenge winner and later systems on the official split, with the final model fixed on validation data before a single test evaluation, and with bootstrap confidence intervals.
- A repeat of every multimodal experiment on a split grouped by source video, after we found that most official test clips share their source video with training clips.
- A modality ablation showing that, with the same encoders, the voice adds a significant gain over face and scene features.
- A pre-registered fourth stage that combines our inputs with the visual features of the best later system and exceeds its published score with p < 0.05, with a person-level check of how much of this gain depends on shared persons.
- A record of the face-only stage, from hand-crafted features to fine-tuned CNNs and frozen foundation encoders, all under the person-level split.
- Controlled comparisons of course and newer training recipes, and of four temporal position encodings.
- An error analysis, a probe analysis of what the labels reward, a group error analysis, and a live practice demo whose feature pipeline we verified against the research pipeline.

# 2. Related work

**First impressions from video.** The First Impressions data were introduced in the ChaLearn 2016 challenge, with crowd-sourced pairwise comparisons converted to continuous scores [@ponce2016]. The 2017 edition added the interview variable and transcripts [@escalante2017ijcnn], and Escalante et al. [@escalante2022] analysed the data and the submitted systems in detail. Güçlütürk et al. [@gucluturk2018] trained audiovisual residual networks end to end. Li [@li2022] summarised short-term facial dynamics as low-frequency spectral maps; frequency-domain descriptions of time have thus already been tried on this dataset.

**The winning system.** Kaya et al. [@kaya2017] computed face features with fine-tuned CNNs, scene features with an ImageNet CNN and acoustic features with openSMILE, trained one regressor per modality and stacked the outputs with decision trees. We keep the structure of one model per modality followed by stacking, but replace each feature extractor with a frozen pretrained encoder and use a linear stacker.

**Recent work.** Gan et al. [@gan2023] used CLIP features of video frames with a stacked ensemble and reported 0.9256 on the interview variable, using the visual modality only. Kang et al. [@kang2026] built a benchmark from First Impressions videos for multimodal large language models and found that many correct personality ratings were not supported by the behavioural cues the models cited. Outside this dataset, recent interview corpora use structured questions and trained raters instead of crowd workers: the AVI Challenge 2025 data contain 644 participants rated on hireability-related dimensions [@li2025avi], and AVI-Personality [@zhang2026avi] contains 3,876 videos from 646 participants rated by personality psychologists and professional recruiters. Alshubaily et al. [@alshubaily2026] showed that listeners who understand the speaker's language give ratings that are easier to predict than those of listeners who do not, a finding that bears on any use of such models outside English.

**Bias.** Jacques Junior et al. [@jacques2021] found perception biases related to gender, age, ethnicity and attractiveness in the First Impressions annotations, and showed that the conversion from pairwise to continuous labels can amplify them. Fabris et al. [@fabris2025] review fairness problems in algorithmic hiring more broadly. Any model trained on these labels will inherit such biases unless they are corrected.

**Position encodings.** An attention layer has no notion of order unless the distance between tokens is supplied to it. Swin [@liu2021swin] learns one bias per relative offset, RoPE [@su2024rope] rotates queries and keys, and Al Shamsi et al. [@alshamsi2026] store the bias as Fourier coefficients, which uses fewer parameters and can be resampled exactly to a new grid. We test whether this last idea, applied to time instead of image space, helps on 15-second clips.

# 3. Data

## 3.1 Dataset and labels

First Impressions V2 [@escalante2017ijcnn] contains 10,000 clips of about 15 s taken from 3,060 English-language YouTube videos in which one person speaks to the camera. Each clip has six continuous labels in [0,1]: the five apparent personality traits and the interview variable. We predict the interview label, which has mean 0.505 and standard deviation 0.148. The column named "neuroticism" in the released files is in fact emotional stability: it correlates at r = +0.88 with the interview label, and the demo reports it under that name.

We used a public Kaggle copy of the ChaLearn release (`muhammadwaqas786/first-impressions`). The validation labels were opened with the key that ChaLearn published, and the test labels were opened as well. The Kaggle copy does not include the transcripts, so we produced our own (Section 6.1). Videos, labels and derived features are not redistributed with our code; the repository contains only the code, the split file and the result tables.

## 3.2 Leakage in the official split

The official split (6,000/2,000/2,000 clips) was made at clip level. Several clips come from the same YouTube video, and therefore from the same person. Of the 3,060 source videos, 1,894 contribute clips to more than one split, and 1,781 of the 2,000 official test clips come from a video that also appears in the training or validation set. A model evaluated on this split may therefore partly recognise the person instead of judging the impression.

## 3.3 Two evaluation protocols

- **Protocol A (official).** The challenge split, which is the only basis for comparison with published results.
- **Protocol B (by person).** A split grouped by YouTube video identifier, made with scikit-learn `GroupShuffleSplit` (seed 42) in two steps: 15% of the people for testing, then 15% of all clips for validation from the rest. It has 6,939/1,533/1,528 clips, and no person appears in two parts. The split is saved in `data/split.csv` and used unchanged in every notebook.

All preprocessing statistics (medians for missing values, scaling, PCA) are computed on training data only. In both protocols, hyperparameters are chosen on the validation set. In the multimodal stage the final models are refitted on training plus validation data before the test evaluation; in the face-only stage the models were trained on the training part only.

# 4. Overview of the project stages

The work was organised as nine notebooks in the style of the course labs. The heavy feature extraction of the multimodal stage ran in Terminal on a laptop, and the notebooks present the code and the results.

| Notebook | Content | Where it ran |
|--------|------------------------------------------------------------------------|---------------|
| 01 | Data, labels, leakage count, face detection and face crops | Colab CPU |
| 02 | Face behaviour features, mean baseline, ridge, Keras MLP, leakage check | Colab |
| 03 | CNN from scratch, MobileNetV2 frozen and fine-tuned | Colab T4 |
| 04 | Clip-level deep features, fusion with behaviour, regularised fine-tuning | Colab T4 |
| 05 | CLIP and DINOv2 features, BatchNorm fix, probes, group errors | Colab T4 |
| 06 | Multimodal feature extraction (face, scene, voice, prosody, text) | Laptop, 243 min |
| 07 | Per-modality ridge, early fusion, stacking, MLP recipes, test evaluation | Laptop |
| 08 | Temporal attention model and position encodings | Laptop |
| 09 | Second experiment: trait predictions and Gan-style features (16 frames, CLIP-L/14-336) | Laptop (extraction 5 h) |

Table 1: Project stages.

# 5. Stage 1: face-only models (protocol B)

## 5.1 Face detection and behaviour features

For each clip we read 16 frames and located the face with the MediaPipe Face Landmarker [@lugaresi2019]; a face was found in 99.4% of the frames. From the landmarks we computed head pose, the 52 blendshape scores, and the size and position of the face, and summarised each over the 16 frames by its mean, standard deviation and frame-to-frame motion. We also saved 8 face crops per clip at 224×224 pixels for the image models.

## 5.2 Models

- **Mean predictor.** The mean training label for every clip.
- **Ridge regression** on the behaviour features, with α chosen on validation (α = 100).
- **Keras MLP** on the same features.
- **A. CNN from scratch** on 96×96 face crops, with the clip score taken as the mean over its 8 crops.
- **B. MobileNetV2** [@sandler2018] pretrained on ImageNet, used frozen as a feature extractor with a new regression head.
- **C. MobileNetV2 fine-tuned** (last 30 layers, learning rate 0.0001).
- **D. Clip-level deep features.** Frozen MobileNetV2 embeddings at 160 px, averaged over the 8 frames, with ridge (α = 10,000) or an MLP.
- **E. Fusion** of the behaviour features with the deep embeddings reduced by PCA to 128 components (73% of the variance), with ridge (α = 1000) or an MLP.
- **F. Regularised fine-tuning.** Stronger augmentation including brightness and contrast, 10 unfrozen layers, learning rate 0.00001, dropout 0.5.
- **G. Fine-tuning with BatchNorm updated** in the 20 unfrozen layers, learning rate 0.00001.
- **H. Frozen foundation encoders.** CLIP ViT-B/32 [@radford2021clip] and DINOv2-small [@oquab2024dinov2] clip-level embeddings with ridge, alone (H1) and fused with the behaviour features (H2), and all three encoders fused (H3).

## 5.3 Results

| Model | MAE | 1 − MAE | R² | Pearson *r* |
|-----------------------------------------|----------|--------------|---------|-----------|
| Mean predictor | 0.1218 | 0.8782 | −0.008 | 0.000 |
| Ridge, behaviour features | 0.1053 | 0.8947 | 0.230 | 0.485 |
| Keras MLP, behaviour features | 0.1065 | 0.8935 | 0.215 | 0.469 |
| A. CNN from scratch | 0.1123 | 0.8877 | 0.122 | 0.367 |
| B. MobileNetV2 frozen | 0.1086 | 0.8914 | 0.165 | 0.408 |
| C. MobileNetV2 fine-tuned | 0.1095 | 0.8905 | 0.164 | 0.417 |
| D1. Ridge, clip-level MobileNetV2 | 0.1062 | 0.8938 | 0.187 | 0.436 |
| D2. MLP, clip-level MobileNetV2 | 0.1068 | 0.8932 | 0.179 | 0.442 |
| E1. Ridge, behaviour + MobileNetV2 | 0.0984 | 0.9016 | 0.309 | 0.561 |
| E2. MLP, behaviour + MobileNetV2 | 0.0978 | 0.9022 | 0.317 | 0.563 |
| F. Fine-tuned, regularised | 0.1074 | 0.8926 | 0.182 | 0.429 |
| G. Fine-tuned, BatchNorm updated | 0.1086 | 0.8914 | 0.171 | 0.418 |
| H1. Ridge, DINOv2-small | 0.1000 | 0.9000 | 0.295 | 0.548 |
| H2. Ridge, behaviour + DINOv2 | 0.0958 | 0.9042 | 0.362 | 0.606 |
| H1. Ridge, CLIP ViT-B/32 | 0.0899 | 0.9101 | 0.420 | 0.648 |
| **H2. Ridge, behaviour + CLIP** | **0.0887** | **0.9113** | **0.439** | **0.664** |
| H3. Ridge, behaviour + all three encoders | 0.0900 | 0.9100 | 0.418 | 0.649 |

Table 2: Face-only models on the protocol B test set (1,528 clips).

The CNN trained from scratch and the fine-tuned MobileNetV2 overfitted strongly: for model C the training MAE fell to 0.05 while the validation MAE stayed at 0.11. Stronger regularisation (F) removed the gap between the training and validation curves but did not improve the test score, and updating BatchNorm (G) did not help either. A frozen general-purpose encoder with a linear model was better than any network we trained on 6,939 clips, and CLIP was clearly better than DINOv2 and MobileNetV2.

Paired bootstrap tests (2,000 resamples) of the MAE gain over the ridge model on behaviour features confirmed these conclusions:

| Model | Gain over ridge (behaviour) | 95% interval |
|-------------------------------|---------------------------|-----------------|
| Fusion with MobileNetV2 (ridge) | +0.0069 | [0.0046, 0.0092] |
| Ridge on CLIP | +0.0155 | [0.0119, 0.0191] |
| Fusion with CLIP | +0.0167 | [0.0138, 0.0195] |
| Ridge on DINOv2 | +0.0053 | [0.0020, 0.0085] |
| Fusion with DINOv2 | +0.0095 | [0.0071, 0.0120] |
| Fusion with all three | +0.0153 | [0.0126, 0.0180] |
| Fine-tuned (BatchNorm updated) | −0.0032 | [−0.0067, 0.0004] |

Table 3: Paired bootstrap comparison of face-only models (protocol B test set).

The fusion with CLIP was also better than the fusion with MobileNetV2 by 0.0097 [0.0075, 0.0122].

## 5.4 Leakage check in the face-only stage

To see how much a random clip split inflates the scores, we repeated two models on a random split of clips with a test set of the same size. With ridge on behaviour features, 91% of the random-split test clips belonged to people seen in training, and the score rose from 0.8947 to 0.8973. With frozen MobileNetV2, 88% of the test clips belonged to seen people, and the score rose from 0.8914 to 0.8940, with a larger change in R² (0.165 to 0.190). Image models thus seem to gain more from recognising people than models on behaviour features do, and for this reason we kept protocol B throughout the project.

# 6. Stage 2: multimodal model

## 6.1 Feature extraction

For each clip we read 16 frames spaced evenly in time and located the face with MediaPipe. A square crop around the landmarks, or a centre crop when no face is found, was encoded with CLIP ViT-L/14 [@radford2021clip], and the 16 vectors were averaged (768 values). Four of the frames were letterboxed without cropping and encoded in the same way, so that clothing, background and lighting are represented (scene, 768 values). The audio was resampled to 16 kHz. From WavLM Base+ [@chen2022wavlm] we kept the mean and standard deviation of the last layer over time (1,536 values), and openSMILE provided the 88 eGeMAPS functionals [@eyben2016]. Because the Kaggle copy has no transcripts, we transcribed the speech with Whisper small.en [@radford2023whisper] during extraction and embedded the text with the `all-mpnet-base-v2` sentence encoder [@reimers2019] (768 values). For the temporal model we also stored the 16 face vectors in time order, a mask of the frames with a detected face, and 16 WavLM segment means, one for each sixteenth of the audio.

Extraction ran on an Apple M1-series MacBook Pro (16-core GPU, 32 GB) in 243 minutes, in shards of 500 clips that could be resumed after an interruption, and no clip failed. A face was detected in 15.91 of the 16 frames on average, and 253 clips (2.5%) produced an almost empty transcript.

| Modality | Encoder | Values per clip |
|------------------|------------------------------------|---------------|
| Face | CLIP ViT-L/14, mean of 16 face crops | 768 |
| Scene | CLIP ViT-L/14, mean of 4 full frames | 768 |
| Voice | WavLM Base+, mean and SD over time | 1,536 |
| Prosody | openSMILE eGeMAPS functionals | 88 |
| Text | Whisper small.en + all-mpnet-base-v2 | 768 |
| All (early fusion) | concatenation of the above | 3,928 |

Table 4: Clip-level features of the multimodal stage.

## 6.2 Models

**Per-modality ridge.** Each feature set was standardised and fitted with ridge regression. The penalty was chosen on the validation set from {1, 3, 10, 30, 100, 300, 1000, 3000, 10,000, 30,000}. A ridge model on all 3,928 features (early fusion) was used as a sixth input to the stacker.

| Input | α, protocol A | α, protocol B |
|-------|--------------------|--------------------|
| Face | 1,000 | 3,000 |
| Scene | 3,000 | 3,000 |
| WavLM | 10,000 | 10,000 |
| eGeMAPS | 100 | 1 |
| Text | 3,000 | 3,000 |
| All | 10,000 | 10,000 |

Table 5: Ridge penalties chosen on the validation sets.

**Stacking.** Following stacked generalisation [@wolpert1992], the stacker is a linear regression with non-negative weights. It is fitted on 5-fold out-of-fold predictions of the six ridge models, with the folds grouped by source video so that a ridge model never predicts a person it was trained on. For the test evaluation, the ridge models and the stacker are refitted on training plus validation data.

**Neural network.** A Keras MLP on all features (input dropout 0.2, one hidden layer of 256 ReLU units, dropout 0.5, sigmoid output, batch size 64, early stopping with patience 15 on a person-grouped 10% of the training data) was trained with three recipes: Adam [@kingma2015] with MSE, Adam with MAE, and AdamW [@loshchilov2019] with cosine decay and Huber loss (δ = 0.05).

## 6.3 Pre-registered selection rule

Before opening the test set we recorded in the research plan that the model with the highest protocol-A validation score would be the final model, and that the test set would be used once. The other test results are given for completeness. Confidence intervals come from 2,000 bootstrap resamples of the test clips, and differences between two models from a paired bootstrap on the same clips. We report one-sided p-values at the 0.05 level: for a difference between two of our models, the share of 20,000 paired resamples in which the gain is zero or negative; for a comparison with a published score, the share of 20,000 resamples in which our test score falls to or below that score.

## 6.4 Validation results

| Model | A: val | B: val |
|---------------------------|----------|----------|
| Mean predictor | 0.8830 | 0.8788 |
| Text | 0.8869 | 0.8845 |
| eGeMAPS | 0.8961 | 0.8927 |
| WavLM | 0.9049 | 0.9030 |
| Scene | 0.9175 | 0.9132 |
| Face | 0.9200 | 0.9146 |
| Early fusion | 0.9243 | 0.9223 |
| **Stacking** | **0.9253** | **0.9225** |
| MLP, Adam + MSE | 0.9217 | – |
| MLP, Adam + MAE | 0.9193 | – |
| MLP, AdamW + cosine + Huber | 0.9222 | – |

Table 6: Validation scores. Stacking was the best model on protocol A validation and was therefore fixed as the final model.

## 6.5 Test results

| Model | A: test | 95% CI | B: test | 95% CI |
|--------------------|----------|-------------|----------|-------------|
| Mean predictor | 0.8817 | 0.8777–0.8855 | 0.8785 | 0.8736–0.8829 |
| Text | 0.8863 | 0.8827–0.8897 | 0.8837 | 0.8791–0.8879 |
| eGeMAPS | 0.8956 | 0.8922–0.8988 | 0.8901 | 0.8858–0.8940 |
| WavLM | 0.9047 | 0.9013–0.9079 | 0.8999 | 0.8961–0.9038 |
| Scene | 0.9176 | 0.9148–0.9203 | 0.9117 | 0.9080–0.9150 |
| Face | 0.9207 | 0.9180–0.9233 | 0.9160 | 0.9126–0.9192 |
| Early fusion | 0.9261 | 0.9234–0.9286 | 0.9214 | 0.9182–0.9244 |
| **Stacking (final)** | **0.9264** | 0.9238–0.9289 | **0.9221** | 0.9189–0.9251 |

Table 7: Test scores for both protocols.

| System | Official test, 1 − MAE |
|----------------------------------------------|-----------------------------|
| Challenge "prior" (mean) [@escalante2022] | 0.8817 |
| Challenge baseline [@escalante2022] | 0.9162 |
| Kaya et al. 2017, challenge winner [@kaya2017] | 0.9209 |
| Gan et al. 2023, visual only [@gan2023] | 0.9256 |
| Ours: stacking (first model, S0) | 0.9264 |
| Ours: stacking + temporal model | 0.9270 |
| Ours: re-implementation of Gan et al. (N2v) | 0.9243 |
| **Ours: fourth stage, final model (N3)** | **0.9280** |

Table 8: Comparison with published results on the official test set.

The final model scores 0.9264 on the official test set. This is 0.0055 above the 2017 winner, and even the lower end of its bootstrap interval (0.9238) lies above the winner's score, so the difference is statistically significant (p < 0.001; also p < 0.001 against the challenge baseline). It is also 0.0008 above the 0.9256 of Gan et al. [@gan2023], the best later result we found, and the stack with the temporal model (Section 7) is 0.0014 above it. These smaller margins are not significant (p = 0.26 for the stacker). Because the predictions behind published scores are not public, a paired test against either system is not possible, and the p-values above treat the published scores as fixed. As a check of our evaluation code, our mean predictor gives 0.8817, the same value the organisers report for their "prior" baseline. Section 6.9 describes the fourth stage, which raised the score to 0.9280.

Under protocol B the final model scores 0.9221, 0.004 lower than under protocol A. The leakage in the official split thus raises the score slightly, but it does not account for the gain over the challenge entries. On the same person-level test clips, the best face-only model of stage 1 scored 0.9113, so the multimodal stage added 0.011.

## 6.6 Stacking weights

| Input | A: weight | B: weight |
|------------------|---------|---------|
| Face | 0.325 | 0.278 |
| Scene | 0.147 | 0.099 |
| WavLM | 0.183 | 0.106 |
| eGeMAPS | 0.000 | 0.033 |
| Text | 0.000 | 0.000 |
| Early fusion (all) | 0.506 | 0.631 |

Table 9: Weights of the non-negative stacker, fitted on training plus validation data.

The early-fusion model receives the largest weight, and face, scene and WavLM each add a separate share. Text receives a weight of zero in both protocols and eGeMAPS almost zero, so their information appears to be covered by the other inputs. Text on its own is only slightly better than the mean, which is perhaps not surprising for 15 s of mostly informal speech.

## 6.7 Modality ablation: where the margin comes from

After the single test evaluation we removed groups of inputs from the stacker, keeping the same encoders, recipe, penalties and folds. The ablation was not used to select any model.

| Inputs to the stacker | A: test | B: test |
|----------------------------|-------|-------|
| Face only (ridge) | 0.9207 | 0.9160 |
| Voice only (WavLM + eGeMAPS) | 0.9048 | 0.9000 |
| Vision: face + scene | 0.9222 | 0.9169 |
| Vision + voice (no text) | 0.9264 | 0.9221 |
| All, with text (final model) | 0.9264 | 0.9221 |

Table 10: Modality ablation on the test sets.

| Paired comparison | A: gain | 95% interval | A: p | B: gain | 95% interval | B: p |
|-----------------------------|-------|-----------------|-------|-------|-----------------|-------|
| Adding voice to vision | +0.0042 | [0.0030, 0.0055] | < 0.001 | +0.0052 | [0.0034, 0.0070] | < 0.001 |
| Final model vs face only | +0.0057 | [0.0042, 0.0072] | < 0.001 | +0.0061 | [0.0042, 0.0079] | < 0.001 |
| Final model vs vision + voice | 0.0000 | [−0.0003, 0.0002] | n.s. | 0.0000 | [−0.0003, 0.0004] | n.s. |

Table 11: Paired bootstrap tests of the ablation (MAE gain, positive means the first model is better; one-sided p-values, n.s. = not significant).

With face and scene features only, our stacker scores 0.9222, below the 0.9256 of Gan et al., so our visual features alone do not explain the margin over their result. Adding the WavLM and eGeMAPS voice features raises the score to 0.9264 under protocol A and from 0.9169 to 0.9221 under protocol B, and in both protocols the paired interval of this gain lies well above zero (p < 0.001), whereas text adds nothing once vision and voice are present. We therefore attribute most of the improvement over earlier systems to the speech encoder, since the best visual-only system did not use the audio at all.

## 6.8 Course recipes and newer recipes

The three MLP recipes differ by at most 0.003 on validation, and all three are below ridge regression on the same features. With 6,000 training clips and 3,928 features, a regularised linear model was difficult to beat once the representation was good. AdamW with cosine decay and Huber loss was slightly better than Adam with MSE (0.9222 against 0.9217), but the difference is too small for us to recommend one recipe over the other. Training with MAE loss, the metric itself, was the weakest of the three (0.9193).

## 6.9 Fourth stage: adding the features of Gan et al.

**Why and how it was planned.** After the first test evaluation our score was above that of Gan et al. [@gan2023] but not significantly so (p = 0.26); with our standard error of about 0.0013, a score near 0.9277 would be needed. Before running anything further, we recorded in the research plan a second experiment with a fixed list of candidates, the same selection rule (highest protocol-A validation score), one more use of the test set for the chosen model, and the promise to report all results whatever they showed.

**Gan-style features.** Gan et al. encoded every frame of each clip with CLIP ViT-L/14 at 336 px and described each frame by its similarity to the text vectors of 1,608 personality adjectives, which the authors published with their code; a stacked ensemble from H2O AutoML then predicted the scores. We followed this with three differences: 16 full frames per clip instead of every frame, to keep the extraction to about five hours on the laptop; the similarity of the mean of the 16 unit-length image vectors instead of a mean of per-frame similarities (the two are equal, since the similarity is linear); and a ridge regressor plus a gradient-boosting regressor (300 trees, learning rate 0.05, 31 leaves) in place of AutoML. No clip failed.

**Trait predictions.** The dataset has five further labels, the apparent Big Five traits, and the interview score is strongly related to them (r = 0.88 with the column labelled neuroticism, which measures emotional stability). Ridge models on all 3,928 features predicted each trait, and their out-of-fold predictions entered the stack as extra inputs.

**Candidates.** S0 is the first model. N1 adds the trait predictions, N2 adds the two Gan-style learners, and N3 adds both. N2v, the two Gan-style learners alone, serves as our re-implementation of Gan et al. All candidates use the same non-negative stacker with person-grouped folds.

| Candidate | A: val | A: test | 95% CI | B: test |
|----------------------------------------|--------|--------|-----------------|--------|
| S0: first model | 0.9253 | 0.9264 | 0.9238–0.9289 | 0.9221 |
| N1: S0 + trait predictions | 0.9255 | 0.9265 | 0.9239–0.9290 | 0.9221 |
| N2v: Gan-style features alone | 0.9228 | 0.9243 | 0.9217–0.9269 | 0.9141 |
| N2: S0 + Gan-style features | 0.9263 | 0.9278 | 0.9253–0.9303 | 0.9220 |
| **N3: S0 + traits + Gan-style (chosen)** | **0.9265** | **0.9280** | 0.9255–0.9305 | 0.9221 |

Table 12: Fourth stage. The model was chosen on protocol A validation before the test set was opened.

| Comparison (one-sided bootstrap, 20,000 resamples) | Gain | 95% interval | p |
|------------------------------------------------------|--------|-----------------|---------|
| N3 vs S0, paired, protocol A | +0.0016 | [0.0010, 0.0021] | < 0.001 |
| N3 vs N2v (our Gan re-implementation), paired, protocol A | +0.0036 | [0.0022, 0.0051] | < 0.001 |
| N3 vs published Gan et al. 0.9256, protocol A | +0.0024 | – | 0.029 |
| N3 vs published Kaya et al. 0.9209, protocol A | +0.0071 | – | < 0.001 |
| N3 vs S0, paired, protocol B | 0.0000 | [−0.0006, 0.0006] | 0.49 |

Table 13: Significance tests of the fourth stage.

**Results.** N3 had the highest validation score and became the final model. On the official test set it scores 0.9280, significantly above the published 0.9256 of Gan et al. (p = 0.029), above our first model (paired gain 0.0016, p < 0.001) and above our re-implementation of their visual system on the same clips (paired gain 0.0036, p < 0.001). Our re-implementation scores 0.9243, a little below their reported value, probably because of the 16 frames and the simpler learners. The trait predictions alone added almost nothing (N1, +0.0001). In the final stack the largest weights go to the trait predictions for agreeableness (0.21) and emotional stability (0.14), the early-fusion model (0.20), the face (0.20), the two Gan-style learners (0.15 and 0.17) and WavLM (0.16).

**The person-level check.** Under protocol B the picture changes. N3 and S0 score the same (0.9221, p = 0.49), and the Gan-style features alone fall from 0.9243 to 0.9141, a drop of 0.010, larger than for any of our own inputs (the face model, for example, drops by 0.005). Features computed from whole frames describe the person, the room and the camera as well as behaviour, and in the official split the same person and room often appear in training and test. The gain of the fourth stage is therefore real on the official benchmark, where all published systems are compared, but it does not carry over to persons the model has not seen.

# 7. Stage 3: temporal model and spectral position bias

## 7.1 Idea

The clip-level features average 16 frames, so they ignore the order of events within a clip: whether the speaker starts hesitantly and becomes more confident, for example. To find out whether the order carries information, we built a small attention model over time. The position information inside the attention was also an opportunity to test a recent idea: Al Shamsi et al. [@alshamsi2026] represent the relative position bias of a vision transformer as a short Fourier series instead of a table of learned values. We applied the same idea to the time axis. Frequency summaries of facial dynamics have been used on this dataset before [@li2022], but we did not find a learned Fourier-series position bias inside temporal attention, compared with a learned table and RoPE, in work on interview or first-impression prediction.

## 7.2 Architecture

Each clip is treated as a sequence of 16 moments. Moment *k* concatenates the *k*-th face vector with the WavLM mean over the *k*-th sixteenth of the audio, both after layer normalisation, and the result is projected to 128 dimensions with a GELU layer. A single block contains two gated residual branches, 4-head attention and a feed-forward layer of width 256. In one variant a third branch, placed before the attention, applies a learnable filter to the FFT of the sequence along time. Each gate is *σ(a)* with *a* initialised to −1, so each branch starts at about a quarter of its full strength. Frames without a detected face are masked in the attention. Mean pooling over time, dropout 0.3 and a sigmoid unit give the score.

We compare four ways of giving the attention the time distance between two moments:

- **None.** No position information; the attention sees an unordered set.
- **Learned offset table**, as in Swin [@liu2021swin]: one value per frame offset (−15 to +15) and head, 124 parameters.
- **RoPE** [@su2024rope]: queries and keys are rotated by an angle proportional to their time; no parameters.
- **Fourier-series bias**, after [@alshamsi2026]: $b(\Delta t)=\sum_{k=1}^{8} a_k\cos(\pi k\Delta t)+b_k\sin(\pi k\Delta t)$ over the normalised time difference Δt in [−1, 1], 8 coefficient pairs per head, 64 parameters. Because it is a continuous function, the same model can be applied to clips with a different number of frames.

The Fourier-series bias was tested with and without the FFT branch. Training used AdamW (learning rate 0.001, weight decay 0.01) with cosine decay, MAE loss, batch size 64, at most 60 epochs and early stopping with patience 10 on a person-grouped 10% of the training data. Each variant was trained with three seeds, and we report the mean; we did not pick the best seed.

Before the real runs we checked the code on synthetic sequences in which the target depends on the trend of a feature over time, so that the average alone is not enough. The same models were then applied, without retraining, to sequences of 8 and 32 moments.

| Position information | Parameters | MAE, 16 moments | MAE, 8 | MAE, 32 |
|--------------------|----------|---------------|------|-------|
| None | 0 | 0.171 | 0.174 | 0.174 |
| Learned offset table | 124 | 0.041 | 0.056 | 0.034 |
| RoPE | 0 | 0.051 | 0.071 | 0.043 |
| Fourier-series bias | 64 | 0.040 | 0.051 | 0.033 |

Table 14: Code check on synthetic sequences (not evidence about the real data).

When the order carries the signal, all three encodings learn it, and the Fourier-series bias matches the learned table with about half as many parameters while transferring slightly better to other lengths. This test only confirms that the implementation works; whether the order carries information in the real clips is examined in the next section.

During development the gates were first initialised at −4 (σ = 0.02) and stayed almost closed. We changed the initial value to −1 before running the comparison below, and recorded the change in the research plan.

## 7.3 Results

| Position information | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Parameters |
|--------------------------------|------|------|------|---------------|----------|
| None | 0.9204 | 0.9231 | 0.9209 | 0.9215 ± 0.0014 | 0 |
| Learned offset table | 0.9211 | 0.9231 | 0.9201 | 0.9214 ± 0.0015 | 124 |
| Fourier-series bias | 0.9216 | 0.9225 | 0.9184 | 0.9208 ± 0.0022 | 64 |
| Fourier-series bias + FFT branch | 0.9203 | 0.9203 | 0.9209 | 0.9205 ± 0.0004 | 64 |
| RoPE | 0.9216 | 0.9198 | 0.9194 | 0.9203 ± 0.0012 | 0 |

Table 15: Temporal position encodings, protocol A validation.

The five variants lie within about one standard deviation of each other, so on 15-second clips the order of the 16 moments did not add measurable information. The Fourier-series bias performed as well as the learned table with about half as many parameters, though not better. The variant with the FFT branch was the most stable across seeds (SD 0.0004). The learned gates ended at 0.23–0.25, close to their initial value (Figure 1).

![Figure 1. Learned Fourier-series time bias of the four attention heads (left) and the final values of the three branch gates (right), for the variant with the FFT branch.](fig_spectral_bias.png){width=95%}

## 7.4 The temporal model inside the stack

Following the rule fixed in advance, we used the best variant on validation (no position information, one seed) as an additional input to the stacker. It raised the validation score from 0.9253 to 0.9256 and the official test score from 0.9264 to 0.9270 (95% interval 0.9244–0.9295; paired MAE gain 0.0006, interval 0.0003–0.0008). Under protocol B the score went from 0.9221 to 0.9223, a gain of 0.0002 (interval −0.0002 to 0.0007), which is not significant. On its own, with face and voice only, the temporal model scores 0.9239 on the official test set and 0.9170 under protocol B.

Since the variant without position information was as good as the others, the small gain of the temporal model probably comes from seeing the 16 frames separately, and not from their order.

# 8. Error analysis and what the labels reward

## 8.1 Compression towards the mean

On the official test set, the predictions of the final model have a standard deviation of 0.113, against 0.146 for the labels, and the least-squares slope of prediction on true score is 0.59 (Pearson r = 0.77, R² = 0.60). Errors are therefore largest at both ends of the scale.

| Quintile of the true score | 1 (lowest) | 2 | 3 | 4 | 5 (highest) |
|--------------------------|----------|-----|-----|-----|-----------|
| MAE | 0.094 | 0.064 | 0.058 | 0.062 | 0.090 |

Table 16: Mean absolute error by quintile of the true score (official test set).

For a practice tool this means that a percentile tells the user more than the raw score, and the demo reports percentiles for this reason.

![Figure 2. Official test results: (a) scores of all models with the 2017 winner and the challenge baseline marked; (b) predictions against true scores; (c) error by quintile of the true score.](fig_results.png){width=100%}

## 8.2 Clips without speech

The 49 official test clips with an almost empty transcript have an MAE of 0.086, against 0.073 for the others, presumably because the voice features carry little information when the person hardly speaks.

## 8.3 What the labels reward: CLIP probes

In the face-only stage we used CLIP zero-shot prompts as probes for seven attributes of each test clip under protocol B, and correlated each probe with the true score and with the predictions of the best face-only model.

| Probe | With true score | With prediction | Can the speaker change it? |
|---------------------|---------------|---------------|--------------------------|
| Looking at the camera | 0.381 | 0.509 | yes |
| Smiling | 0.051 | 0.053 | yes |
| Well lit | 0.386 | 0.548 | partly (lighting) |
| High image quality | 0.290 | 0.302 | partly (camera) |
| Makeup | 0.128 | 0.218 | – |
| Apparent female | 0.099 | 0.190 | no |
| Young | 0.036 | 0.145 | no |

Table 17: Pearson correlation of CLIP probes with the true interview score and with model predictions (protocol B test set).

The "well lit" probe correlated with the true score about as strongly as the "looking at the camera" probe, and both correlated more strongly with the predictions than with the labels: the model relies on these cues more than the raters do. A ridge model on the appearance and image-condition probes alone (lighting, quality, age, gender, makeup) explained 15% of the variance of the labels (R² = 0.149), about as much as the probes for smiling and looking at the camera (R² = 0.143). It seems, then, that the labels mix behaviour a candidate can practise with factors such as lighting and camera quality.

![Figure 3. Correlation of CLIP probes with the true score and with the model's predictions.](fig_probes.png){width=80%}

## 8.4 Errors by group

We split the protocol B test clips at the median of each probe (764 clips per half) and compared the error and the mean bias (prediction minus truth) of the best face-only model.

| Attribute | Half | MAE | Bias |
|---------------------|-----------|------|------|
| Image quality | higher | 0.0851 | −0.016 |
| | lower | 0.0923 | +0.009 |
| Apparent gender | more female | 0.0946 | −0.001 |
| | less female | 0.0828 | −0.007 |
| Age | younger | 0.0902 | +0.004 |
| | older | 0.0872 | −0.012 |
| Looking at the camera | more | 0.0882 | −0.010 |
| | less | 0.0892 | +0.002 |
| Lighting | better | 0.0883 | −0.006 |
| | worse | 0.0891 | −0.002 |

Table 18: Error and bias by group (protocol B test set, best face-only model).

The mean bias of every group stayed within ±0.016. The error was higher for lower-quality images and for clips that CLIP rates as more female. These differences are small, but they indicate that the quality of the user's camera affects the score, and the demo should say so to the user.

# 9. Live practice demo

## 9.1 Design

We built a demo that runs offline on the same laptop and opens from a desktop shortcut. The main process reads the camera with OpenCV and the microphone with `sounddevice`, and runs MediaPipe on every frame. A separate process loads CLIP ViT-L/14, WavLM and openSMILE and every 3 s scores the last 15 s of video and audio. The models are plain numpy copies of the ridge regressors and the stacker, trained with the same recipe as the final model but without the text input, because Whisper is too slow for live use. Without text, the official test score of the stacker is unchanged at 0.9264 (validation 0.9253). The same scorer also predicts two other viewer ratings in the dataset, emotional stability and extraversion.

The screen shows:

- the face landmarks and live cues: eye contact, smile, voice level and light on the face;
- the stacking network drawn with its actual weights, with each input's activity;
- percentiles for the interview score, emotional stability and extraversion against the training data;
- short tips, given only for cues that differ between the top and bottom quarters of the training data.

At the end of a session the demo saves the last screen and the scores in a session folder, only when the user asks for it.

The demo does not try to detect stress or deception. The labels contain nothing about either, and we know of no reliable method for detecting lies from video; the demo reports emotional stability as rated by viewers, which is what the data contain.

## 9.2 Verification

To check that the demo computes the same features as the research pipeline, we passed 40 randomly chosen official test clips through its code. The face, scene and voice embeddings had a cosine similarity of 1.000 with the stored features. On this small sample the demo scores reached 1 − MAE = 0.916 and r = 0.77 against the labels, with the same compression towards the mean as the full model. A first live run by the author, silent and not smiling, gave an interview score of 0.32 (6th percentile), which is the expected direction.

# 10. Discussion

## 10.1 Answers to the research questions

**RQ1.** Frozen encoders with linear models score 0.9264 on the official test set, significantly above the 2017 winner (p < 0.001), and 0.0008 above the best later result we found, a margin that is not significant (p = 0.26). With the visual features of that system and the trait predictions added (fourth stage), the score rises to 0.9280, significantly above it (p = 0.029).

**RQ2.** Under the person-level protocol the score falls by 0.004 to 0.9221. The leakage of the official split is real but small for this kind of model; the gain over the challenge entries does not depend on it. The extra gain of the fourth stage, however, disappears under protocol B.

**RQ3.** Face and scene features are the strongest single inputs, followed by WavLM. The voice adds a significant 0.004–0.005 to vision in both protocols, while text adds nothing once vision and voice are present.

**RQ4.** The course recipes and the newer recipes gave almost the same scores, and none of the MLPs beat ridge regression. In the face-only stage, transfer learning helped only when the pretrained network was used frozen; fine-tuning on 6,939 clips overfitted.

**RQ5.** The order of 16 moments in a 15-second clip did not add measurable information, and the four position encodings tied. The Fourier-series bias matched the learned table with half the parameters.

## 10.2 Source of the improvement

In our view, two things account for the gain over the 2017 systems. The first is the quality of the frozen representations: a single ridge model on all features already scores 0.9261, and stacking adds little to it. The second is the audio, since our visual stack on its own stays below the best visual-only result and only the WavLM features lift the combined model above it. Against the best later system, the margin became significant only after we added its own visual features to our stack, and this extra gain did not carry over to unseen persons. It is worth adding that the whole study, including feature extraction, ran on a single laptop.

## 10.3 Limitations

- The labels are crowd impressions of YouTube vloggers, not hiring outcomes or ratings of interview performance by trained assessors such as those in recent interview corpora [@li2025avi; @zhang2026avi].
- The official split shares people between training and test. Protocol B removes this, but published results, including ours on protocol A, are affected by it.
- All speakers use English and the raters' backgrounds are not controlled. Our search found no public Arabic dataset with observer ratings of interview-style videos: the Arabic personality resources we found are text-only, or use self-reported personality on a small sample whose videos are not shared. The behaviour of the model for Arabic speakers is therefore untested, and the results of Alshubaily et al. [@alshubaily2026] suggest that it may differ.
- The model compresses extreme scores towards the mean.
- Feature extraction was run once, and the temporal model in the stack used one seed.
- The official test set was used twice, once for each pre-registered experiment. Both selection rules were written down before the test set was opened.
- Our re-implementation of Gan et al. used 16 frames and simpler learners and scored 0.9243, below their published 0.9256.
- The comparison with published systems uses their reported scores; their predictions are not available for a paired test.

## 10.4 Ethics

The labels contain documented perception biases [@jacques2021], and our probes show that lighting and image quality affect the scores. The model should not be used to screen or rank real applicants [@fabris2025]. We present it only as a practice aid, limit its feedback to cues the user can change, and state its limits on screen. The demo runs offline and stores nothing unless the user saves a session.

## 10.5 Future work

- A small Arabic dataset of mock-interview videos, recorded with consent and rated by Arabic-speaking observers, to test how far these impressions carry across language and culture. This is planned as a separate study.
- Longer recordings, such as full answers to interview questions, may contain temporal information that 15-second clips do not; the temporal model and the Fourier-series bias can be applied to them without retraining the position parameters.
- Calibration of the output to reduce the compression towards the mean, for example by isotonic regression on validation data.
- Feedback that separates the cues a candidate can change from those of the recording conditions, with a check of the camera and lighting before a session.

# 11. Reproducibility

**Code.** All code, notebooks, the split file and the result tables are at <https://github.com/Ismailzamareh/interview-coach> (Apache License 2.0).

**Hardware and software.** Notebooks 01–05 ran on Google Colab (CPU, then a T4 GPU). Feature extraction and notebooks 07–08 ran on an Apple M1-series MacBook Pro with a 16-core GPU and 32 GB of memory, with Python 3.12, scikit-learn, Keras 3 on the PyTorch backend, Hugging Face Transformers, openSMILE and MediaPipe. The package list is in `requirements-mac.txt`.

**Data access.** The dataset must be obtained from ChaLearn or the Kaggle copy under its research terms. The Kaggle token is read from the terminal without being saved. No videos, labels or features are stored in the repository.

**Running the pipeline.**

1. Download the data and create the split (notebook 01, `data/split.csv`).
2. Extract the multimodal features: `python -m src.icoach.run_step6 --workers 6` (about 4 hours on the laptop above; resumable).
3. Run notebooks 07 and 08 for the fusion and temporal results, and `python src/icoach/ablation_modalities.py` for the ablation.
4. For the fourth stage, extract the Gan-style features with `python -m src.icoach.gan_features` (about 5 hours; resumable; adjective list in `data/psyclip_1608_descriptors.txt`, MIT licence) and run notebook 09. `python src/icoach/pvalues.py` recomputes the p-values of the first model.
5. Train the demo models with `python -m app.train_demo_models` and start the demo with the desktop shortcut or `python -m app.live_demo`.

**Randomness.** All splits use seed 42. Bootstrap intervals use 2,000 resamples with seed 0. The temporal models use seeds 0, 1 and 2.

**Result files.** `07_validation.csv`, `07_test.csv`, `07_compare_winner.csv`, `08_modes_val.csv`, `08_modes_summary.csv`, `08_test.csv`, `09_modality_ablation.csv`, `09_expN_validation.csv`, `09_expN_test.csv` and `09_expN_pvalues.csv` hold the numbers of Sections 6–8, and `02_*` to `05_*` those of Section 5. The demo check (`demo_check.csv`) contains labels of individual clips and is therefore kept out of the public repository.

# 12. Conclusion

Frozen CLIP, WavLM, eGeMAPS and Whisper features, with one ridge regressor per modality and a non-negative linear stacker, predicted the ChaLearn interview score at 1 − MAE = 0.9264 on the official test set, significantly above the 0.9209 of the 2017 winner (p < 0.001), and the ablation shows that the voice features add a significant share of this. With the visual features of the best later system and the trait predictions added, the score rose to 0.9280, significantly above its published 0.9256 (p = 0.029). On a split without shared persons the score was 0.9221 with or without these additions. Networks trained or fine-tuned on the 7,000 available clips did not reach the frozen encoders, and the newer training recipes did not change this. Information about the order of moments within 15-second clips did not help, whichever position encoding was used. The model is now available as a live practice demo, which shows its limits next to the scores.

# References

[[REFS]]
