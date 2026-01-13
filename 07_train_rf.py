from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

IN_CSV = Path("features_mfcc_leaky.csv")
SEED = 42

N_ESTIMATORS = [200, 500]
MAX_DEPTH = [None, 10, 20]
MIN_SAMPLES_LEAF = [1, 2, 4]

def main():
    df = pd.read_csv(IN_CSV)
    feat_cols = [c for c in df.columns if c.startswith(("mfcc_", "delta_"))]

    train_df = df[df["split"] == "train"]
    val_df   = df[df["split"] == "val"]
    test_df  = df[df["split"] == "test"]

    X_train = train_df[feat_cols].to_numpy()
    y_train = train_df["label"].to_numpy()

    X_val = val_df[feat_cols].to_numpy()
    y_val = val_df["label"].to_numpy()

    X_test = test_df[feat_cols].to_numpy()
    y_test = test_df["label"].to_numpy()

    best_f1 = -1
    best_cfg = None
    best_model = None

    print("Tuning Random Forest...\n")

    for n in N_ESTIMATORS:
        for d in MAX_DEPTH:
            for leaf in MIN_SAMPLES_LEAF:
                clf = RandomForestClassifier(
                    n_estimators=n,
                    max_depth=d,
                    min_samples_leaf=leaf,
                    random_state=SEED,
                    n_jobs=-1
                )
                clf.fit(X_train, y_train)

                y_val_pred = clf.predict(X_val)
                f1 = f1_score(y_val, y_val_pred, average="macro")
                print(f"n={n:<3} depth={str(d):<4} leaf={leaf} | val macro-F1 = {f1:.3f}")

                if f1 > best_f1:
                    best_f1 = f1
                    best_cfg = (n, d, leaf)
                    best_model = clf

    print("\nBest hyperparameters:")
    print(f"  n_estimators = {best_cfg[0]}")
    print(f"  max_depth    = {best_cfg[1]}")
    print(f"  min_leaf     = {best_cfg[2]}")
    print(f"  Validation macro-F1 = {best_f1:.3f}")

    print("\n=== TEST SET EVALUATION ===")
    y_test_pred = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_test_pred)
    f1_macro = f1_score(y_test, y_test_pred, average="macro")

    print(f"Accuracy: {acc:.3f}")
    print(f"Macro-F1: {f1_macro:.3f}\n")

    print("Classification report:")
    print(classification_report(y_test, y_test_pred))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_test_pred))

    # save feature importances for explainability later
    imp = pd.Series(best_model.feature_importances_, index=feat_cols).sort_values(ascending=False)
    imp.to_csv("rf_feature_importances.csv")
    print("\nSaved feature importances to rf_feature_importances.csv")
    print("Done ✅")

if __name__ == "__main__":
    main()
