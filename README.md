# Speech Emotion Recognition on RAVDESS (4-class) — Classical ML Pipeline

This repository implements an end-to-end Speech Emotion Recognition (SER) pipeline on **RAVDESS** using **MFCC-based features** and classical machine learning models (**SVM** and **Random Forest**).  
It includes three evaluation settings:

1) **Speaker-independent** split (actor-level) — realistic / no leakage  
2) **Speaker-independent + training-only augmentation**  
3) **Speaker-dependent (leaky)** split (utterance-level) — illustrates leakage impact

---

## Project Structure

### Folders
- `ravdess/`  
  Original dataset folder (raw `.wav` files).
- `preprocessed_wav_16k_3s/`  
  Preprocessed audio (16 kHz, mono, fixed 3 seconds).
- `splits/`  
  Speaker-independent split outputs (CSV + actor lists).
- `splits_leaky/`  
  Speaker-dependent (leaky) split outputs.
- `data_augmented/`  
  Augmented training audio (noise-added).
- `plots_kmeans/`  
  PCA plots for non-leaky setup.
- `plots_kmeans_leaky/`  
  PCA plots for leaky setup.

### Key Files (scripts)
- `01_build_metadata.py`  
  Build metadata CSV from raw RAVDESS and filter to **speech-only** + **4 emotions**.
- `02_preprocess_audio.py`  
  Preprocess audio to **16 kHz**, **mono**, **3 s** (pad/crop), amplitude normalization.
- `03_make_splits.py`  
  Create **speaker-independent** (actor-level) train/val/test splits.
- `03b_make_splits_leaky.py`  
  Create **speaker-dependent** (leaky) utterance-level train/val/test splits.
- `04_extract_mfcc_vectors.py`  
  Extract MFCC statistics (mean/std) + delta MFCC statistics → fixed-length vectors.
- `05_kmeans_pca.py`  
  Unsupervised analysis (k-means + PCA plots).
- `06_train_svm.py`  
  Train/tune SVM (RBF) and evaluate on test set.
- `07_train_rf.py`  
  Train/tune Random Forest and evaluate on test set.
- `08_rf_explainability.py`  
  Random Forest feature importances + top-feature plot.
- `09_augment_train_data.py`  
  Generate training-only audio augmentation (additive noise).
- `10_build_augmented_metadata.py`  
  Build metadata/features CSV for the augmented experiment.
- `config.py`  
  Centralized configuration (paths, constants, etc).

### Main Outputs (CSVs / figures)
- `metadata_4class.csv`  
  Metadata for selected subset (before preprocessing).
- `metadata_4class_preprocessed.csv`  
  Metadata pointing to preprocessed `.wav`.
- `features_mfcc.csv`  
  MFCC feature vectors (baseline).
- `features_mfcc_augmented.csv`  
  MFCC feature vectors for augmented experiment.
- `features_mfcc_leaky.csv`  
  MFCC feature vectors for leaky split setup.
- `rf_feature_importances.csv`  
  Random Forest feature importances.
- `rf_top_features.png`  
  Plot of top feature importances.
- `plots_kmeans*/`  
  PCA visualizations.

---

## Setup

### 1) Create environment & install dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
