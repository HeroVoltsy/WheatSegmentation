import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

MASK_DIR = Path("project_1_wheat/gwfss_segmentation/masks")
OUTPUT_DIR = Path("outputs/gwfss")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

samples = []

for path in sorted(MASK_DIR.glob("*.png")):
    arr = np.asarray(Image.open(path).convert("RGB"))
    pixels = arr.reshape(-1, 3)

    # Sample pixels to keep clustering lightweight.
    rng = np.random.default_rng(42)
    idx = rng.choice(
        len(pixels),
        size=min(20000, len(pixels)),
        replace=False
    )

    samples.append(pixels[idx])

X = np.concatenate(samples).astype(np.float32)

print("Sampled pixels:", len(X))

for k in [3, 4, 5, 6, 8]:
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        batch_size=4096,
        n_init=3
    )

    labels = model.fit_predict(X)

    counts = np.bincount(labels)
    order = np.argsort(counts)[::-1]

    print(f"\n{'=' * 55}")
    print(f"K = {k}")

    for i in order:
        center = np.round(model.cluster_centers_[i]).astype(int)
        percentage = counts[i] / len(X) * 100

        print(
            f"Cluster {i}: "
            f"RGB={tuple(center)} | "
            f"{counts[i]:,} pixels | "
            f"{percentage:.2f}%"
        )

# Save detailed color diagnostics.
model = MiniBatchKMeans(
    n_clusters=5,
    random_state=42,
    batch_size=4096,
    n_init=5
)

labels = model.fit_predict(X)

rows = []

for i, center in enumerate(model.cluster_centers_):
    rows.append({
        "cluster": i,
        "red": round(float(center[0]), 2),
        "green": round(float(center[1]), 2),
        "blue": round(float(center[2]), 2),
        "pixels": int(np.sum(labels == i)),
        "percentage": float(np.mean(labels == i) * 100)
    })

pd.DataFrame(rows).to_csv(
    OUTPUT_DIR / "mask_color_clusters.csv",
    index=False
)

print("\nSaved:", OUTPUT_DIR / "mask_color_clusters.csv")
