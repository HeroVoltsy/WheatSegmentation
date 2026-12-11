import json
import shutil
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIG
# ============================================================

ROOT = Path("project_1_wheat")
OUT = Path("outputs/training")

IMAGE_DIR = ROOT / "gwfss_segmentation/images"
MASK_DIR = ROOT / "gwfss_segmentation/masks"

IMG_OUT = OUT / "gwfss/images"
MASK_OUT = OUT / "gwfss/masks"

for path in [IMG_OUT, MASK_OUT]:
    path.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (512, 512)
MAX_COLOR_DISTANCE = 60

SEED = 42

# Official GWFSS palette.
PALETTE = {
    0: ("background", (0, 0, 0)),
    1: ("head",       (50, 255, 132)),
    2: ("stem",       (50, 132, 255)),
    3: ("leaf",       (214, 255, 50)),
}

CLASS_IDS = np.array(list(PALETTE.keys()))
COLORS = np.array(
    [PALETTE[i][1] for i in CLASS_IDS],
    dtype=np.float32
)

CLASS_NAMES = {
    i: PALETTE[i][0] for i in PALETTE
}

# ============================================================
# MASK DECODING
# ============================================================

def decode_mask(mask):
    rgb = np.asarray(mask.convert("RGB"), dtype=np.float32)

    pixels = rgb.reshape(-1, 3)

    distances = np.sqrt(
        ((pixels[:, None, :] - COLORS[None, :, :]) ** 2).sum(axis=2)
    )

    nearest = distances.argmin(axis=1)
    min_distance = distances.min(axis=1)

    labels = CLASS_IDS[nearest].astype(np.uint8)

    # Preserve uncertain pixels as ignore_index=255.
    labels[min_distance > MAX_COLOR_DISTANCE] = 255

    labels = labels.reshape(rgb.shape[:2])

    return labels, min_distance.reshape(rgb.shape[:2])


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def extract_features(mask, sample):
    h, w = mask.shape
    total = h * w

    features = {
        "sample": sample,
        "width": w,
        "height": h,
        "total_pixels": total,
    }

    for class_id, class_name in CLASS_NAMES.items():

        binary = mask == class_id
        coords = np.argwhere(binary)

        count = len(coords)

        features[f"{class_name}_pixels"] = count
        features[f"{class_name}_ratio"] = count / total

        if count:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)

            features[f"{class_name}_bbox_xmin"] = int(x_min)
            features[f"{class_name}_bbox_ymin"] = int(y_min)
            features[f"{class_name}_bbox_xmax"] = int(x_max)
            features[f"{class_name}_bbox_ymax"] = int(y_max)

            features[f"{class_name}_centroid_x"] = float(coords[:, 1].mean())
            features[f"{class_name}_centroid_y"] = float(coords[:, 0].mean())

            labels, n_components = ndimage.label(binary)

            component_sizes = np.bincount(labels.ravel())[1:]

            features[f"{class_name}_components"] = int(n_components)
            features[f"{class_name}_largest_component"] = (
                int(component_sizes.max()) if len(component_sizes) else 0
            )
        else:
            for field in [
                "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax",
                "centroid_x", "centroid_y",
                "components", "largest_component"
            ]:
                features[f"{class_name}_{field}"] = 0

    features["ignored_pixels"] = int((mask == 255).sum())
    features["ignored_ratio"] = float((mask == 255).mean())

    return features


# ============================================================
# PROCESS DATA
# ============================================================

records = []
errors = []

image_paths = sorted(IMAGE_DIR.glob("*"))

print("=" * 65)
print("GWFSS TRAINING DATA PREPARATION")
print("=" * 65)

for image_path in image_paths:

    if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    sample = image_path.stem
    mask_path = MASK_DIR / f"{sample}.png"

    if not mask_path.exists():
        errors.append({
            "sample": sample,
            "error": "Missing mask"
        })
        continue

    try:
        image = Image.open(image_path).convert("RGB")
        mask_image = Image.open(mask_path).convert("RGB")

        if image.size != mask_image.size:
            errors.append({
                "sample": sample,
                "error": f"Image-mask mismatch: {image.size} vs {mask_image.size}"
            })
            continue

        # Preserve original aspect ratio only if already at target size.
        # Current development samples are 512x512.
        if image.size != IMAGE_SIZE:
            image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            mask_image = mask_image.resize(
                IMAGE_SIZE, Image.Resampling.NEAREST
            )

        mask, distances = decode_mask(mask_image)

        # Save processed image and class-ID mask.
        image.save(IMG_OUT / f"{sample}.png")

        Image.fromarray(mask, mode="L").save(
            MASK_OUT / f"{sample}.png"
        )

        np.save(MASK_OUT / f"{sample}.npy", mask)

        # Feature engineering.
        features = extract_features(mask, sample)

        features["mean_palette_distance"] = float(distances.mean())
        features["p95_palette_distance"] = float(
            np.percentile(distances, 95)
        )

        records.append(features)

        print(
            f"{sample}: "
            f"ignored={features['ignored_ratio']:.2%}, "
            f"head={features['head_ratio']:.2%}, "
            f"stem={features['stem_ratio']:.2%}, "
            f"leaf={features['leaf_ratio']:.2%}"
        )

    except Exception as exc:
        errors.append({
            "sample": sample,
            "error": str(exc)
        })


# ============================================================
# SAVE FEATURE TABLES
# ============================================================

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No GWFSS image-mask pairs were processed.")

df.to_csv(OUT / "gwfss_features.csv", index=False)

pd.DataFrame(errors).to_json(
    OUT / "gwfss_errors.json",
    orient="records",
    indent=2
)

# Per-class aggregate distribution.
distribution = []

for class_id, class_name in CLASS_NAMES.items():
    column = f"{class_name}_pixels"

    distribution.append({
        "class_id": class_id,
        "class_name": class_name,
        "total_pixels": int(df[column].sum()),
        "mean_pixels_per_image": float(df[column].mean()),
        "mean_ratio": float(df[f"{class_name}_ratio"].mean()),
        "images_present": int((df[column] > 0).sum()),
    })

pd.DataFrame(distribution).to_csv(
    OUT / "gwfss_class_distribution.csv",
    index=False
)

# ============================================================
# REPRODUCIBLE IMAGE-LEVEL SPLIT
# ============================================================

samples = df["sample"].tolist()

if len(samples) >= 5:
    train_samples, val_samples = train_test_split(
        samples,
        test_size=0.2,
        random_state=SEED
    )
else:
    train_samples = samples
    val_samples = []

splits = {
    "seed": SEED,
    "strategy": "image_level_random_split",
    "train": sorted(train_samples),
    "validation": sorted(val_samples),
    "note": (
        "Development sample only. "
        "Use domain-aware splitting with the full dataset."
    )
}

with open(OUT / "gwfss_splits.json", "w") as f:
    json.dump(splits, f, indent=2)

# ============================================================
# SAVE PREPROCESSING CONFIGURATION
# ============================================================

config = {
    "dataset": "GWFSS",
    "image_size": list(IMAGE_SIZE),
    "image_channels": 3,
    "image_dtype": "uint8",
    "image_normalization": "divide_by_255_at_training_time",
    "mask_dtype": "uint8",
    "mask_encoding": "class_id",
    "ignore_index": 255,
    "max_color_distance": MAX_COLOR_DISTANCE,
    "classes": {
        str(i): {
            "name": name,
            "rgb": list(color)
        }
        for i, (name, color) in PALETTE.items()
    },
    "seed": SEED,
}

with open(OUT / "gwfss_preprocessing_config.json", "w") as f:
    json.dump(config, f, indent=2)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETE")
print("=" * 65)

print("Processed pairs:", len(df))
print("Failed pairs:", len(errors))
print("Training images:", len(train_samples))
print("Validation images:", len(val_samples))

print("\nClass distribution:")
print(pd.DataFrame(distribution).to_string(index=False))

print("\nOutput:", OUT.resolve())
