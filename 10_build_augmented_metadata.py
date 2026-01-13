import pandas as pd
from pathlib import Path

df = pd.read_csv("splits/metadata_with_splits.csv")

aug_rows = []

for _, row in df.iterrows():
    aug_rows.append(row)

    if row["split"] == "train":
        aug = row.copy()
        aug["file_path_preprocessed"] = (
            "data_augmented/" +
            Path(row["file_path_preprocessed"]).name.replace(".wav", "_noise.wav")
        )
        aug_rows.append(aug)

df_aug = pd.DataFrame(aug_rows)
df_aug.to_csv("splits/metadata_with_splits_augmented.csv", index=False)

print("Original rows:", len(df))
print("Augmented rows:", len(df_aug))
