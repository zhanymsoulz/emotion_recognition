from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import librosa

IN_CSV = Path("splits_leaky/metadata_with_splits_leaky.csv")
OUT_CSV = Path("features_mfcc_leaky.csv")

# MFCC settings (standard for SER)
SR = 16000
N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 256

def extract_mfcc_stats(wav_path: str) -> np.ndarray:
    """
    Return a fixed-length vector:
    [mfcc_mean(40), mfcc_std(40), delta_mean(40), delta_std(40)]
    total dim = 160
    """
    y, sr = librosa.load(wav_path, sr=SR, mono=True)

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )
    delta = librosa.feature.delta(mfcc)

    # time-aggregate to fixed length (mean/std over frames)
    feat = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        delta.mean(axis=1), delta.std(axis=1)
    ], axis=0)

    return feat.astype(np.float32)

def main():
    df = pd.read_csv(IN_CSV)

    feats = []
    failures = 0

    for p in df["file_path_preprocessed"]:
        try:
            feats.append(extract_mfcc_stats(p))
        except Exception as e:
            failures += 1
            feats.append(None)
            print(f"[FAIL] {p} -> {e}")

    df["feat"] = feats
    df_ok = df.dropna(subset=["feat"]).reset_index(drop=True)

    X = np.stack(df_ok["feat"].to_numpy())
    # expand into columns for easy ML usage
    colnames = (
        [f"mfcc_mean_{i}" for i in range(N_MFCC)] +
        [f"mfcc_std_{i}" for i in range(N_MFCC)] +
        [f"delta_mean_{i}" for i in range(N_MFCC)] +
        [f"delta_std_{i}" for i in range(N_MFCC)]
    )
    feat_df = pd.DataFrame(X, columns=colnames)

    out = pd.concat([df_ok.drop(columns=["feat"]), feat_df], axis=1)
    out.to_csv(OUT_CSV, index=False)

    print("\n=== MFCC feature extraction done ===")
    print("Input rows:", len(df))
    print("Output rows:", len(out))
    print("Failures:", failures)
    print("Feature dim:", X.shape[1])
    print("Saved:", OUT_CSV)

if __name__ == "__main__":
    main()
