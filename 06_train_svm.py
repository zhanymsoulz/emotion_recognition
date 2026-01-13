from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

IN_CSV = Path("features_mfcc_leaky.csv")
SEED = 42

# hyperparameter grid (keep small and reasonable)
C_VALUES = [0.1, 1, 10]
GAMMA_VALUES = ["scale", 0.01, 0.1]

def main():
    df = pd.read_csv(IN_CSV)

    feat_cols = [c for c in df.columns if c.startswith(("mfcc_", "delta_"))]

    # split data
    train_df = df[df["split"] == "train"]
    val_df   = df[df["split"] == "val"]
    test_df  = df[df["split"] == "test"]

    X_train = train_df[feat_cols].to_numpy()
    y_train = train_df["label"].to_numpy()

    X_val = val_df[feat_cols].to_numpy()
    y_val = val_df["label"].to_numpy()

    X_test = test_df[feat_cols].to_numpy()
    y_test = test_df["label"].to_numpy()

    # -------------------------------
    # Standardization (fit on TRAIN)
    # -------------------------------
    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_s = scaler.transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # -------------------------------
    # Hyperparameter tuning on VAL
    # -------------------------------
    best_f1 = -1
    best_cfg = None
    best_model = None

    print("Tuning SVM hyperparameters...\n")

    for C in C_VALUES:
        for gamma in GAMMA_VALUES:
            clf = SVC(
                kernel="rbf",
                C=C,
                gamma=gamma,
                random_state=SEED
            )
            clf.fit(X_train_s, y_train)

            y_val_pred = clf.predict(X_val_s)
            f1 = f1_score(y_val, y_val_pred, average="macro")

            print(f"C={C:<4} gamma={gamma:<7} | val macro-F1 = {f1:.3f}")

            if f1 > best_f1:
                best_f1 = f1
                best_cfg = (C, gamma)
                best_model = clf

    print("\nBest hyperparameters:")
    print(f"  C = {best_cfg[0]}")
    print(f"  gamma = {best_cfg[1]}")
    print(f"  Validation macro-F1 = {best_f1:.3f}")

    # -------------------------------
    # Final evaluation on TEST
    # -------------------------------
    print("\n=== TEST SET EVALUATION ===")

    y_test_pred = best_model.predict(X_test_s)

    acc = accuracy_score(y_test, y_test_pred)
    f1_macro = f1_score(y_test, y_test_pred, average="macro")

    print(f"Accuracy:   {acc:.3f}")
    print(f"Macro-F1:   {f1_macro:.3f}\n")

    print("Classification report:")
    print(classification_report(y_test, y_test_pred))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_test_pred))

    print("\nDone ✅")

if __name__ == "__main__":
    main()
