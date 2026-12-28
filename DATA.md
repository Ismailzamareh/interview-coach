# Data

This repository does **not** contain the videos, face images, labels or extracted features.
They come from the **ChaLearn First Impressions V2** dataset, which is shared for research use
under the organisers' terms. Please obtain the data yourself:

- ChaLearn LAP: https://chalearnlap.cvc.uab.cat/dataset/24/description/
- Copy used in this project: Kaggle `muhammadwaqas786/first-impressions` (videos and annotation files).
  The validation labels are opened with the key published by ChaLearn on the dataset page.

`notebooks/01_data_and_faces.ipynb` downloads the data with the Kaggle API and rebuilds every
file under `data/`.

## Dataset dossier

| Item | Detail |
|---|---|
| Name and version | ChaLearn First Impressions V2 (CVPR 2017 ChaLearn LAP job-candidate screening challenge) |
| Owner | ChaLearn Looking at People (Escalante et al., 2017) |
| Copy used | Kaggle `muhammadwaqas786/first-impressions` (videos and annotation files) |
| Access date | 24 November 2026 |
| Licence and permitted use | Research use under the organisers' terms; the data are not redistributed in this repository. The code in this repository is under Apache 2.0 (`LICENSE`). |
| One example | One 15-second clip of one person speaking English to the camera, cut from a YouTube video |
| Size | 10,000 clips from 3,060 YouTube videos |
| Labels | `interview` score in [0, 1] (our target) and the Big Five trait scores, built from crowd-sourced pairwise comparisons of clips |
| Target statistics | Mean 0.505, standard deviation 0.148 |
| Missing data | The Kaggle copy has no transcripts, so they were produced with Whisper (small.en). A face was found in 99.4% of the sampled frames. |
| Duplicates and leakage | 1,894 of the 3,060 videos have clips in more than one official part, and 1,781 of the 2,000 official test clips come from videos also present in training or validation. The person-level split below removes this. |
| Known limits and possible bias | English-speaking YouTube vloggers only; labels are viewer impressions, not hiring outcomes; ratings reward lighting and image quality (notebook 05). |

## What is included here

| File | Content |
|---|---|
| `data/split.csv` | Our person-level split: clip name, YouTube id and `train` / `val` / `test`. Clips from the same YouTube video (same person) are always in the same part. |
| `results/*.csv` | All result tables reported in the paper. |
| `figures/*.png` | All figures. |

## Splits used

| Protocol | Train / validation / test clips | Purpose |
|---|---|---|
| Official ChaLearn split | 6,000 / 2,000 / 2,000 | Direct comparison with the CVPR 2017 challenge |
| Person-level split (`data/split.csv`) | 6,939 / 1,533 / 1,528 | No person appears in more than one part |

In the official split, 1,894 of the 3,060 YouTube videos have clips in more than one part.
