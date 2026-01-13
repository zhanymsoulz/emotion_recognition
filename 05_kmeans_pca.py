from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.cluster import normalized_mutual_info_score

IN_CSV = Path("features_mfcc_leaky.csv")
OUT_DIR = Path("plots_kmeans_leaky")
SEED = 42
K = 4

def main():
    df = pd.read_csv(IN_CSV)

    feat_cols = [c for c in df.columns if c.startswith(("mfcc_", "delta_"))]
    X = df[feat_cols].to_numpy()
    y = df["label"].to_numpy()
    split = df["split"].to_numpy()

    # --- Fit scaler on TRAIN only (avoid leakage) ---
    scaler = StandardScaler()
    scaler.fit(X[split == "train"])
    Xs = scaler.transform(X)

    # --- PCA for visualization (fit on TRAIN only) ---
    pca = PCA(n_components=2, random_state=SEED)
    pca.fit(Xs[split == "train"])
    Xp = pca.transform(Xs)

    # --- k-means (unsupervised) on the standardized features ---
    # Fit on ALL data is fine for a pure "structure visualization",
    # but to be strict, you can fit on train only and predict others.
    km = KMeans(n_clusters=K, random_state=SEED, n_init=20)
    km.fit(Xs[split == "train"])
    clusters = km.predict(Xs)
    df["cluster"] = clusters
    df["pca1"] = Xp[:, 0]
    df["pca2"] = Xp[:, 1]

    # --- clustering quality metrics ---
    # silhouette uses distances; compute on train (cleanest)
    sil_train = silhouette_score(Xs[split == "train"], clusters[split == "train"])
    # NMI measures agreement between clusters and true labels (not required, but nice)
    # compute on train
    nmi_train = normalized_mutual_info_score(y[split == "train"], clusters[split == "train"])

    print("Silhouette (train):", round(float(sil_train), 4))
    print("NMI (train):", round(float(nmi_train), 4))
    print()

    # cluster -> most common label mapping table (train)
    train_df = df[df["split"] == "train"]
    table = pd.crosstab(train_df["cluster"], train_df["label"], normalize="index").round(3)
    print("Cluster -> label distribution (train):")
    print(table)
    print()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Plot 1: PCA colored by TRUE LABELS (all points) ---
    plt.figure(figsize=(7, 6))
    for lab in sorted(df["label"].unique()):
        mask = df["label"] == lab
        plt.scatter(df.loc[mask, "pca1"], df.loc[mask, "pca2"], label=lab, s=18, alpha=0.8)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("PCA of MFCC features — colored by true emotion")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pca_true_labels.png", dpi=200)
    plt.close()

    # --- Plot 2: PCA colored by CLUSTER ID (all points) ---
    plt.figure(figsize=(7, 6))
    for c in range(K):
        mask = df["cluster"] == c
        plt.scatter(df.loc[mask, "pca1"], df.loc[mask, "pca2"], label=f"cluster {c}", s=18, alpha=0.8)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title(f"PCA of MFCC features — k-means clusters (k={K})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pca_kmeans_clusters.png", dpi=200)
    plt.close()

    # --- Optional: save df with pca + cluster for later analysis ---
    df.to_csv(OUT_DIR / "features_with_pca_and_clusters.csv", index=False)

    print("Saved plots to:", OUT_DIR)
    print("Saved CSV to:", OUT_DIR / "features_with_pca_and_clusters.csv")
    print("Done ✅")

if __name__ == "__main__":
    main()
