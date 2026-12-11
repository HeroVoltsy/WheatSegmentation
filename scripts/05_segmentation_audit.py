import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

BASE = Path("outputs/training")
IMG_DIR = BASE / "gwfss/images"
MASK_DIR = BASE / "gwfss/masks"

OUT = BASE / "gwfss/audit"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: ("Background", (0, 0, 0)),
    1: ("Head", (50, 255, 132)),
    2: ("Stem", (50, 132, 255)),
    3: ("Leaf", (214, 255, 50)),
}

COLORS = np.array([CLASSES[i][1] for i in range(4)], dtype=np.uint8)

# ------------------------------------------------------------
# VISUAL AUDIT
# ------------------------------------------------------------

samples = sorted(IMG_DIR.glob("*.png"))

for image_path in samples:
    name = image_path.stem

    image = np.asarray(Image.open(image_path).convert("RGB"))
    mask = np.asarray(
        Image.open(MASK_DIR / f"{name}.png")
    )

    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)

    for class_id, (_, color) in CLASSES.items():
        color_mask[mask == class_id] = color

    color_mask[mask == 255] = (255, 0, 255)

    overlay = (
        0.55 * image.astype(np.float32)
        + 0.45 * color_mask.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original image")

    axes[1].imshow(color_mask)
    axes[1].set_title("Decoded semantic mask")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / f"{name}_audit.png", dpi=120)
    plt.close()

# ------------------------------------------------------------
# CLASS FREQUENCY AND WEIGHTS
# ------------------------------------------------------------

counts = np.zeros(4, dtype=np.int64)

for path in MASK_DIR.glob("*.png"):
    mask = np.asarray(Image.open(path))

    for class_id in range(4):
        counts[class_id] += np.sum(mask == class_id)

total = counts.sum()
frequencies = counts / total

# Square-root inverse-frequency weighting.
# Less aggressive than direct inverse-frequency weighting.
weights = 1.0 / np.sqrt(np.maximum(frequencies, 1e-12))
weights /= weights.mean()

class_weights = {
    str(i): {
        "name": CLASSES[i][0],
        "pixels": int(counts[i]),
        "frequency": float(frequencies[i]),
        "weight": float(weights[i]),
    }
    for i in range(4)
}

with open(OUT / "class_weights.json", "w") as f:
    json.dump(class_weights, f, indent=2)

print("\nCLASS WEIGHTS")
print("-" * 55)

for i, data in class_weights.items():
    print(
        f"{data['name']:12s} "
        f"frequency={data['frequency']:.4f} "
        f"weight={data['weight']:.3f}"
    )

print("\nVisual audits:", len(samples))
print("Saved to:", OUT)
