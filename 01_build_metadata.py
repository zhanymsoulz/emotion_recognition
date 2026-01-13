# 01_build_metadata.py
from __future__ import annotations
from pathlib import Path
import pandas as pd
import soundfile as sf

from config import RAVDESS_ROOT, USE_SPEECH_ONLY, EMOTION_MAP_4

def parse_ravdess_filename(wav_path: Path) -> dict:
    """
    Example filename:
    03-01-02-05-02-02-12.wav
    parts:
      0: modality
      1: vocal_channel
      2: emotion
      3: intensity
      4: statement
      5: repetition
      6: actor
    """
    stem = wav_path.stem
    parts = stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Unexpected RAVDESS name format: {wav_path.name}")

    modality_code   = parts[0]  # "03"
    vocal_code      = parts[1]  # "01"
    emotion_code    = parts[2]  # "02" etc.
    intensity_code  = parts[3]  # "01" or "02"
    statement_code  = parts[4]
    repetition_code = parts[5]
    actor_code      = parts[6]  # "01".."24"

    return {
        "file_path": str(wav_path),
        "modality_code": modality_code,
        "vocal_channel_code": vocal_code,
        "emotion_code": emotion_code,
        "intensity_code": intensity_code,
        "statement_code": statement_code,
        "repetition_code": repetition_code,
        "actor_id": int(actor_code),
    }

def get_audio_stats(wav_path: Path) -> dict:
    # read only header-ish info fast
    data, sr = sf.read(str(wav_path), always_2d=False)
    duration = len(data) / sr
    channels = 1 if getattr(data, "ndim", 1) == 1 else data.shape[1]
    return {"sample_rate": int(sr), "duration_sec": float(duration), "channels": int(channels)}

def main():
    wavs = sorted(RAVDESS_ROOT.rglob("*.wav"))
    if not wavs:
        raise SystemExit(f"No .wav found under {RAVDESS_ROOT}. Check the path.")

    rows = []
    for w in wavs:
        meta = parse_ravdess_filename(w)

        # Filter: speech only (RAVDESS: 03=speech, 04=song)
        if USE_SPEECH_ONLY and meta["modality_code"] != "03":
            continue

        # Filter: keep only your 4 classes
        if meta["emotion_code"] not in EMOTION_MAP_4:
            continue

        meta["label"] = EMOTION_MAP_4[meta["emotion_code"]]

        # add audio stats
        meta.update(get_audio_stats(w))
        rows.append(meta)

    df = pd.DataFrame(rows).sort_values(["actor_id", "label", "file_path"]).reset_index(drop=True)

    out = RAVDESS_ROOT / "metadata_4class.csv"
    df.to_csv(out, index=False)
    print(f"Saved: {out}")
    print(df["label"].value_counts())
    print("Actors:", sorted(df["actor_id"].unique()))
    print("Total files:", len(df))

if __name__ == "__main__":
    main()
