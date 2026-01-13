from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf

# -------- settings (you can change, but keep fixed once chosen) --------
TARGET_SR = 16000
TARGET_SEC = 3.0
TARGET_SAMPLES = int(TARGET_SR * TARGET_SEC)

INPUT_CSV = Path("metadata_4class.csv")
OUT_DIR = Path("preprocessed_wav_16k_3s")   # new folder
OUT_CSV = Path("metadata_4class_preprocessed.csv")

# ----------------------------------------------------------------------

def to_mono(y: np.ndarray) -> np.ndarray:
    # librosa.load already returns mono if mono=True, but keep safety
    if y.ndim == 1:
        return y
    return np.mean(y, axis=0)

def peak_normalize(y: np.ndarray, peak: float = 0.99) -> np.ndarray:
    m = np.max(np.abs(y)) if len(y) else 0.0
    if m == 0:
        return y
    return (y / m) * peak

def pad_or_center_crop(y: np.ndarray, target_len: int) -> np.ndarray:
    n = len(y)
    if n == target_len:
        return y
    if n < target_len:
        pad = target_len - n
        return np.pad(y, (0, pad), mode="constant")
    # n > target_len: center crop
    start = (n - target_len) // 2
    return y[start:start + target_len]

def process_one(in_path: str) -> tuple[np.ndarray, int]:
    # Load with librosa: mono + resample in one step
    y, sr = librosa.load(in_path, sr=TARGET_SR, mono=True)
    y = to_mono(y)
    y = peak_normalize(y)
    y = pad_or_center_crop(y, TARGET_SAMPLES)
    return y.astype(np.float32), TARGET_SR

def main():
    df = pd.read_csv(INPUT_CSV)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_paths = []
    failures = 0

    for i, row in df.iterrows():
        in_path = row["file_path"]
        try:
            y, sr = process_one(in_path)

            # Create a stable output filename: keep original name
            in_name = Path(in_path).name
            out_path = OUT_DIR / in_name

            sf.write(out_path, y, sr, subtype="PCM_16")
            out_paths.append(str(out_path))

        except Exception as e:
            failures += 1
            out_paths.append(None)
            print(f"[FAIL] {in_path} -> {e}")

    df["file_path_preprocessed"] = out_paths
    df["target_sr"] = TARGET_SR
    df["target_sec"] = TARGET_SEC

    # Drop failed rows if any
    df_ok = df.dropna(subset=["file_path_preprocessed"]).reset_index(drop=True)

    df_ok.to_csv(OUT_CSV, index=False)

    print("\n=== Preprocessing done ===")
    print("Input rows:", len(df))
    print("Output rows:", len(df_ok))
    print("Failures:", failures)
    print("Saved CSV:", OUT_CSV)
    print("Saved wavs folder:", OUT_DIR)

if __name__ == "__main__":
    main()
