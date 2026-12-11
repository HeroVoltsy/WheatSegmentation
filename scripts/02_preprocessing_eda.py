import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("project_1_wheat")
OUTPUT = Path("outputs")

GWHD = ROOT / "gwhd_detection"
GWFSS = ROOT / "gwfss_segmentation"

OUT_DET = OUTPUT / "gwhd"
OUT_SEG = OUTPUT / "gwfss"

for directory in [
    OUT_DET / "processed",
    OUT_DET / "plots",
    OUT_SEG / "processed/images",
    OUT_SEG / "processed/masks",
    OUT_SEG / "plots",
]:
    directory.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ============================================================
# UTILITIES
# ============================================================

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def get_image_size(path):
    with Image.open(path) as img:
        return img.size


def get_image_field(row):
    """Handle Hugging Face image feature representations."""
    if isinstance(row, dict):
        return row.get("image", {})
    return {}


def get_mask_field(row):
    if isinstance(row, dict):
        return row.get("mask", {})
    return {}


def plot_save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


# ============================================================
# 1. GWHD DETECTION EDA
# ============================================================

print("\n" + "=" * 65)
print("GWHD DETECTION EDA")
print("=" * 65)

det_records = []
det_errors = []
det_boxes = []

det_images = sorted((GWHD / "images").glob("*.jpg"))
det_annotations = GWHD / "annotations"

for image_path in tqdm(det_images, desc="GWHD audit"):

    annotation_path = det_annotations / f"{image_path.stem}.json"

    if not annotation_path.exists():
        det_errors.append({
            "sample": image_path.stem,
            "error": "Missing annotation"
        })
        continue

    try:
        width, height = get_image_size(image_path)
        ann = load_json(annotation_path)

        objects = ann.get("objects", {})
        boxes = objects.get("bbox", objects.get("boxes", []))
        categories = objects.get("category", objects.get("categories", []))

        if boxes is None:
            boxes = []
        if categories is None:
            categories = []

        # Accommodate annotation schemas with nested lists.
        if isinstance(boxes, dict):
            boxes = boxes.get("bbox", boxes.get("boxes", []))

        n_boxes = len(boxes)

        valid_boxes = 0
        invalid_boxes = 0

        for j, box in enumerate(boxes):
            try:
                # Expected GWHD representation: [x, y, width, height]
                x, y, bw, bh = map(float, box)

                valid = (
                    np.isfinite([x, y, bw, bh]).all()
                    and bw > 0 and bh > 0
                    and x >= 0 and y >= 0
                    and x + bw <= width + 1
                    and y + bh <= height + 1
                )

                if valid:
                    valid_boxes += 1
                    det_boxes.append({
                        "sample": image_path.stem,
                        "x": x,
                        "y": y,
                        "width": bw,
                        "height": bh,
                        "area": bw * bh,
                        "relative_area": (bw * bh) / (width * height),
                    })
                else:
                    invalid_boxes += 1

            except (TypeError, ValueError):
                invalid_boxes += 1

        det_records.append({
            "sample": image_path.stem,
            "width": width,
            "height": height,
            "n_boxes": n_boxes,
            "valid_boxes": valid_boxes,
            "invalid_boxes": invalid_boxes,
            "domain": ann.get("domain"),
            "country": ann.get("country"),
            "location": ann.get("location"),
            "development_stage": ann.get("development_stage"),
            "file_size_bytes": image_path.stat().st_size,
            "sha256": sha256(image_path),
        })

    except Exception as e:
        det_errors.append({
            "sample": image_path.stem,
            "error": str(e)
        })

det_df = pd.DataFrame(det_records)
boxes_df = pd.DataFrame(det_boxes)

det_df.to_csv(OUT_DET / "gwhd_image_audit.csv", index=False)
boxes_df.to_csv(OUT_DET / "gwhd_boxes.csv", index=False)
save_json(det_errors, OUT_DET / "gwhd_errors.json")

if not det_df.empty:

    print("\nGWHD SUMMARY")
    print("-" * 50)
    print(f"Images: {len(det_df)}")
    print(f"Bounding boxes: {det_df['n_boxes'].sum()}")
    print(f"Valid boxes: {det_df['valid_boxes'].sum()}")
    print(f"Invalid boxes: {det_df['invalid_boxes'].sum()}")
    print(f"Mean boxes/image: {det_df['n_boxes'].mean():.2f}")
    print(f"Mean image size: {det_df['width'].mean():.1f} x {det_df['height'].mean():.1f}")

    for column in ["domain", "country", "development_stage"]:
        print(f"\n{column.upper()} DISTRIBUTION")
        print(det_df[column].fillna("Missing").value_counts().to_string())

    # Boxes per image
    plt.figure(figsize=(8, 5))
    sns.histplot(det_df["n_boxes"], bins=15, kde=True)
    plt.xlabel("Bounding boxes per image")
    plt.title("GWHD: Object Count Distribution")
    plot_save(OUT_DET / "plots/boxes_per_image.png")

    # Bounding box area
    if not boxes_df.empty:
        plt.figure(figsize=(8, 5))
        sns.histplot(boxes_df["relative_area"], bins=20)
        plt.xlabel("Bounding box area / image area")
        plt.title("GWHD: Relative Bounding Box Area")
        plot_save(OUT_DET / "plots/relative_box_area.png")

    # Metadata distributions
    for column in ["country", "domain", "development_stage"]:
        values = det_df[column].fillna("Missing").value_counts()

        plt.figure(figsize=(9, 5))
        sns.barplot(x=values.values, y=values.index)
        plt.xlabel("Number of images")
        plt.title(f"GWHD: {column.title()} Distribution")
        plot_save(OUT_DET / f"plots/{column}_distribution.png")

# ============================================================
# 2. GWFSS SEGMENTATION EDA + PREPROCESSING
# ============================================================

print("\n" + "=" * 65)
print("GWFSS SEGMENTATION EDA")
print("=" * 65)

seg_records = []
seg_errors = []
mask_palette_counts = Counter()
mask_class_records = []

seg_images = sorted((GWFSS / "images").glob("*.jpg"))
seg_masks = GWFSS / "masks"
seg_annotations = GWFSS / "annotations"

# A global mapping from RGB tuples to integer class IDs.
# Determined from observed mask colors, not assumed class names.

all_colors = set()

for image_path in seg_images:
    mask_path = seg_masks / f"{image_path.stem}.png"

    if not mask_path.exists():
        seg_errors.append({
            "sample": image_path.stem,
            "error": "Missing mask"
        })
        continue

    try:
        with Image.open(mask_path) as mask_img:
            mask = np.array(mask_img)

        if mask.ndim == 2:
            colors = np.unique(mask)
            colors = [(int(v),) for v in colors]
        elif mask.ndim == 3:
            colors = np.unique(
                mask.reshape(-1, mask.shape[-1]), axis=0
            )
            colors = [tuple(map(int, c)) for c in colors]
        else:
            raise ValueError(f"Unexpected mask dimensions: {mask.shape}")

        all_colors.update(colors)

    except Exception as e:
        seg_errors.append({
            "sample": image_path.stem,
            "error": str(e)
        })

# Deterministic palette mapping.
color_list = sorted(all_colors)
color_to_id = {
    color: idx for idx, color in enumerate(color_list)
}

palette_mapping = [
    {
        "class_id": class_id,
        "original_value": list(color)
    }
    for color, class_id in color_to_id.items()
]

save_json(palette_mapping, OUT_SEG / "mask_palette_mapping.json")

for image_path in tqdm(seg_images, desc="GWFSS processing"):

    mask_path = seg_masks / f"{image_path.stem}.png"
    annotation_path = seg_annotations / f"{image_path.stem}.json"

    if not mask_path.exists():
        continue

    try:
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        with Image.open(mask_path) as mask_img:
            original_mask = np.array(mask_img)

        if original_mask.ndim == 2:
            pixel_colors = original_mask.reshape(-1, 1)
        elif original_mask.ndim == 3:
            pixel_colors = original_mask.reshape(-1, original_mask.shape[-1])
        else:
            raise ValueError("Unsupported mask format")

        # Check source dimensions before preprocessing.
        original_image_size = image.size
        original_mask_size = (
            Image.open(mask_path).size
        )

        aligned = original_image_size == original_mask_size

        # Convert each original mask color/value to an integer ID.
        if original_mask.ndim == 2:
            processed_mask = np.zeros(
                original_mask.shape, dtype=np.uint8
            )
            for color, class_id in color_to_id.items():
                processed_mask[
                    original_mask == color[0]
                ] = class_id
        else:
            processed_mask = np.zeros(
                original_mask.shape[:2], dtype=np.uint8
            )
            for color, class_id in color_to_id.items():
                condition = np.all(
                    original_mask == np.array(color), axis=-1
                )
                processed_mask[condition] = class_id

        # Resize both to 512x512, keeping mask labels discrete.
        image = image.resize(
            (512, 512), Image.Resampling.BILINEAR
        )

        mask_pil = Image.fromarray(processed_mask)
        mask_pil = mask_pil.resize(
            (512, 512), Image.Resampling.NEAREST
        )

        processed_mask = np.array(mask_pil, dtype=np.uint8)

        # Save processed image and integer mask.
        image.save(
            OUT_SEG / "processed/images" / f"{image_path.stem}.jpg",
            quality=85,
            optimize=True
        )

        np.save(
            OUT_SEG / "processed/masks" / f"{image_path.stem}.npy",
            processed_mask
        )

        # Per-class pixel proportions.
        total_pixels = processed_mask.size
        unique_ids, counts = np.unique(
            processed_mask, return_counts=True
        )

        proportions = {}

        for class_id, count in zip(unique_ids, counts):
            proportion = float(count / total_pixels)
            proportions[int(class_id)] = proportion

            mask_class_records.append({
                "sample": image_path.stem,
                "class_id": int(class_id),
                "pixels": int(count),
                "proportion": proportion,
            })

        ann = load_json(annotation_path) if annotation_path.exists() else {}

        seg_records.append({
            "sample": image_path.stem,
            "original_width": original_image_size[0],
            "original_height": original_image_size[1],
            "mask_width": original_mask_size[0],
            "mask_height": original_mask_size[1],
            "aligned": aligned,
            "n_classes": len(unique_ids),
            "class_proportions": json.dumps(proportions),
            "file_size_bytes": image_path.stat().st_size,
            "sha256": sha256(image_path),
        })

    except Exception as e:
        seg_errors.append({
            "sample": image_path.stem,
            "error": str(e)
        })

seg_df = pd.DataFrame(seg_records)
class_df = pd.DataFrame(mask_class_records)

seg_df.to_csv(OUT_SEG / "gwfss_image_audit.csv", index=False)
class_df.to_csv(OUT_SEG / "gwfss_class_distribution.csv", index=False)
save_json(seg_errors, OUT_SEG / "gwfss_errors.json")

if not seg_df.empty:

    print("\nGWFSS SUMMARY")
    print("-" * 50)
    print(f"Images processed: {len(seg_df)}")
    print(f"Image-mask aligned: {seg_df['aligned'].sum()}")
    print(f"Misaligned: {(~seg_df['aligned']).sum()}")
    print(f"Observed mask classes: {len(color_to_id)}")

    print("\nMASK PALETTE")
    for item in palette_mapping:
        print(item)

    if not class_df.empty:

        aggregate = (
            class_df.groupby("class_id")
            .agg(
                total_pixels=("pixels", "sum"),
                mean_proportion=("proportion", "mean"),
                samples_present=("sample", "nunique")
            )
            .reset_index()
        )

        aggregate.to_csv(
            OUT_SEG / "gwfss_aggregate_class_distribution.csv",
            index=False
        )

        print("\nAGGREGATE CLASS DISTRIBUTION")
        print(aggregate.to_string(index=False))

        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=aggregate,
            x="class_id",
            y="mean_proportion"
        )
        plt.xlabel("Encoded mask class")
        plt.ylabel("Mean per-image pixel proportion")
        plt.title("GWFSS: Mean Pixel Distribution by Class")
        plot_save(OUT_SEG / "plots/class_distribution.png")

        # Per-image class composition
        pivot = class_df.pivot_table(
            index="sample",
            columns="class_id",
            values="proportion",
            fill_value=0
        )

        pivot.plot(
            kind="bar",
            stacked=True,
            figsize=(11, 6)
        )
        plt.ylabel("Pixel proportion")
        plt.title("GWFSS: Class Composition per Image")
        plt.legend(title="Class ID", bbox_to_anchor=(1.02, 1))
        plot_save(OUT_SEG / "plots/class_composition.png")

# ============================================================
# 3. VISUAL SAMPLE GRID
# ============================================================

print("\nGenerating visual sample grids...")

valid_seg = [
    p for p in seg_images
    if (seg_masks / f"{p.stem}.png").exists() and (OUT_SEG / "processed/masks" / f"{p.stem}.npy").exists()
][:6]

if valid_seg:
    fig, axes = plt.subplots(
        len(valid_seg), 3,
        figsize=(12, 4 * len(valid_seg))
    )

    if len(valid_seg) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, image_path in enumerate(valid_seg):

        image = Image.open(image_path).convert("RGB")
        mask = np.load(
            OUT_SEG / "processed/masks" / f"{image_path.stem}.npy"
        )

        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"{image_path.stem}: Image")

        axes[i, 1].imshow(mask, cmap="tab20", interpolation="nearest")
        axes[i, 1].set_title("Encoded mask")

        axes[i, 2].imshow(image)
        axes[i, 2].imshow(
            mask,
            cmap="tab20",
            alpha=0.45,
            interpolation="nearest"
        )
        axes[i, 2].set_title("Overlay")

        for ax in axes[i]:
            ax.axis("off")

    plot_save(OUT_SEG / "plots/segmentation_samples.png")

# ============================================================
# 4. DATASET MANIFEST
# ============================================================

manifest = {
    "project": "Global Wheat Head Segmentation",
    "detection": {
        "images": len(det_df),
        "annotations": len(det_boxes),
        "valid_boxes": int(det_df["valid_boxes"].sum()) if not det_df.empty else 0,
        "errors": len(det_errors),
    },
    "segmentation": {
        "images": len(seg_df),
        "classes": len(color_to_id),
        "aligned_pairs": int(seg_df["aligned"].sum()) if not seg_df.empty else 0,
        "errors": len(seg_errors),
        "palette_mapping": palette_mapping,
    },
    "outputs": str(OUTPUT),
}

save_json(manifest, OUTPUT / "dataset_manifest.json")

# ============================================================
# 5. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("EDA AND PREPROCESSING COMPLETE")
print("=" * 65)

print("\nDetection:")
print(f"  Images: {len(det_df)}")
print(f"  Boxes: {len(boxes_df)}")

print("\nSegmentation:")
print(f"  Processed pairs: {len(seg_df)}")
print(f"  Classes: {len(color_to_id)}")

print("\nOutput directory:")
print(OUTPUT.resolve())

print("\nGenerated files:")
for path in sorted(OUTPUT.rglob("*")):
    if path.is_file():
        print(f"  {path} ({path.stat().st_size / 1024:.1f} KB)")
