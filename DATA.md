# Data

This repository does **not** contain the videos, face images, labels or extracted features.
They come from the **ChaLearn First Impressions V2** dataset, which is shared for research use
under the organisers' terms. Please obtain the data yourself:

- ChaLearn LAP: https://chalearnlap.cvc.uab.cat/dataset/24/description/
- Copy used in this project: Kaggle `muhammadwaqas786/first-impressions` (videos and annotation files).
  The validation labels are opened with the key published by ChaLearn on the dataset page.

`notebooks/01_data_and_faces.ipynb` downloads the data with the Kaggle API and rebuilds every
file under `data/`.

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
