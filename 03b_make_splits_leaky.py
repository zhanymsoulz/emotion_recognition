from pathlib import Path
import numpy as np
import pandas as pd

INPUT_CSV = Path("metadata_4class_preprocessed.csv")
OUT_DIR = Path("splits_leaky")
SEED = 42

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

def main():
    df = pd.read_csv(INPUT_CSV)

    # random shuffle of utterances (speaker leakage!)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    n = len(df)
    n_train = int(TRAIN_FRAC * n)
    n_val = int(VAL_FRAC * n)

    df.loc[:n_train-1, "split"] = "train"
    df.loc[n_train:n_train+n_val-1, "split"] = "val"
    df.loc[n_train+n_val:, "split"] = "test"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "metadata_with_splits_leaky.csv"
    df.to_csv(out_csv, index=False)

    print("Speaker-dependent (leaky) split created ⚠️")
    print(df["split"].value_counts())
    print()

    print("Actors per split (overlap expected):")
    for s in ["train", "val", "test"]:
        print(s, sorted(df[df["split"] == s]["actor_id"].unique()))

    print("\nSaved:", out_csv)

if __name__ == "__main__":
    main()
