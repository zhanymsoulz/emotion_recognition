import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
import pandas as pd

df = pd.read_csv("splits/metadata_with_splits.csv")
train_df = df[df["split"] == "train"]

OUT_DIR = Path("data_augmented")
OUT_DIR.mkdir(exist_ok=True)

def add_noise(y, noise_level=0.005):
    noise = np.random.randn(len(y))
    return y + noise_level * noise

for _, row in train_df.iterrows():
    y, sr = librosa.load(row["file_path_preprocessed"], sr=16000)
    
    y_aug = add_noise(y)
    
    out_path = OUT_DIR / Path(row["file_path_preprocessed"]).name.replace(".wav", "_noise.wav")
    sf.write(out_path, y_aug, sr)
