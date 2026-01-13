from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

INPUT_CSV = Path("metadata_4class_preprocessed.csv")  # use preprocessed csv
OUT_DIR = Path("splits")
SEED = 42

# actor-level split sizes for 24 actors
N_TRAIN = 16
N_VAL = 4
N_TEST = 4

def main():
    df = pd.read_csv(INPUT_CSV)

    actors = sorted(df["actor_id"].unique().tolist())
    if len(actors) != (N_TRAIN + N_VAL + N_TEST):
        raise ValueError(
            f"Expected {N_TRAIN+N_VAL+N_TEST} actors total, got {len(actors)}. "
            f"Adjust N_TRAIN/N_VAL/N_TEST."
        )

    rng = np.random.default_rng(SEED)
    rng.shuffle(actors)

    train_actors = sorted(actors[:N_TRAIN])
    val_actors = sorted(actors[N_TRAIN:N_TRAIN + N_VAL])
    test_actors = sorted(actors[N_TRAIN + N_VAL:])

    # assign split label
    def which_split(actor_id: int) -> str:
        if actor_id in train_actors: return "train"
        if actor_id in val_actors: return "val"
        return "test"

    df["split"] = df["actor_id"].apply(which_split)

    # hard checks: no overlap
    assert set(train_actors).isdisjoint(val_actors)
    assert set(train_actors).isdisjoint(test_actors)
    assert set(val_actors).isdisjoint(test_actors)

    # save outputs
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "metadata_with_splits.csv", index=False)

    (OUT_DIR / "train_actors.txt").write_text("\n".join(map(str, train_actors)) + "\n")
    (OUT_DIR / "val_actors.txt").write_text("\n".join(map(str, val_actors)) + "\n")
    (OUT_DIR / "test_actors.txt").write_text("\n".join(map(str, test_actors)) + "\n")

    # quick sanity prints
    print("Train actors:", train_actors)
    print("Val actors:", val_actors)
    print("Test actors:", test_actors)
    print()

    print("Rows per split:")
    print(df["split"].value_counts())
    print()

    print("Label distribution per split:")
    print(pd.crosstab(df["split"], df["label"], normalize="index").round(3))
    print()

    # final guarantee: actors per split are disjoint in the dataframe
    a_train = set(df[df["split"] == "train"]["actor_id"].unique())
    a_val = set(df[df["split"] == "val"]["actor_id"].unique())
    a_test = set(df[df["split"] == "test"]["actor_id"].unique())
    assert a_train.isdisjoint(a_val) and a_train.isdisjoint(a_test) and a_val.isdisjoint(a_test)

    print("Speaker-independent split checks passed ✅")
    print("Saved:", OUT_DIR / "metadata_with_splits.csv")

if __name__ == "__main__":
    main()
