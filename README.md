# 03 · Image Classification (Cat vs. Dog)

## Problem
Classify RGB images into **Cat** (`0`) or **Dog** (`1`) using dimensionality reduction and a kernel Support Vector Machine.

## Dataset / Inputs
- **Original:** Kaggle Dogs vs. Cats (`train.zip`), resized to `50x50` RGB.
- **Fallback:** Synthetic separable `50x50x3` image feature generator in `src/model.py` (300 samples).

## Architecture
```mermaid
flowchart LR
    A["RGB Image (50x50x3)"] --> B["Flatten + StandardScaler"]
    B --> C["PCA (80% variance)"]
    C --> D["SVC (RBF kernel)"]
    D --> E["Cat / Dog + Confidence"]
```

## Tech Stack
`scikit-learn`, `Pillow`, `numpy`, `joblib`, `streamlit`

## Metrics / Evaluation
- **Demo Accuracy:** `100.00%` (on synthetic separable features; classical PCA+SVM typically achieves ~65–72% on raw Kaggle Dogs vs. Cats).

## Limitations
- Flattening raw pixels loses spatial invariance; a CNN or pretrained backbone is required for high real-world accuracy.

## Local Run
```bash
python src/model.py
streamlit run app.py
```
