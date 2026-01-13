import pandas as pd
import matplotlib.pyplot as plt

# load importance
imp = pd.read_csv("rf_feature_importances.csv", index_col=0)

# take top-k features
TOP_K = 20
top = imp.head(TOP_K)

plt.figure(figsize=(8, 6))
top[::-1].plot(kind="barh", legend=False)
plt.xlabel("Feature importance")
plt.title(f"Top {TOP_K} most important MFCC-based features (Random Forest)")
plt.tight_layout()
plt.savefig("rf_top_features.png", dpi=200)
plt.show()
