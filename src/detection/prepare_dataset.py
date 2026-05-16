"""
src/prepare_data.py
====================
STEP 1 — Convert annotations.csv to YOLO format and build dataset.

What this script does:
  1. Reads annotations.csv
  2. Converts each bounding box to YOLO axis-aligned format (normalized)
  3. Splits 70 images → 56 train / 7 val / 7 test  (80 / 10 / 10, seed=42)
  4. Copies images + writes label .txt files into yolo_dataset/
  5. Writes dataset.yaml
  6. Saves 5 verification images (GT boxes drawn) to results/verify/

YOLO label format (one line per tube):
  class_id  x_center  y_center  width  height    (all 0–1 normalized)

Run from project root:
  python src/prepare_data.py
"""

import os
import sys
import math
import shutil
import random
import cv2
import numpy as np
import pandas as pd

# ── CONFIG ────────────────────────────────────────────────────────────────────
ANNOTATIONS_CSV = "annotations.csv"
IMAGES_DIR      = "images"
DATASET_DIR     = "yolo_dataset"
VERIFY_DIR      = os.path.join("results", "verify")
IMG_W           = 640
IMG_H           = 480
VAL_RATIO       = 0.10   # 10% → 7 images
TEST_RATIO      = 0.10   # 10% → 7 images
RANDOM_SEED     = 42
N_VERIFY        = 5      # number of annotated preview images to save
# ─────────────────────────────────────────────────────────────────────────────


def convert_to_yolo(bbox_x, bbox_y, bbox_w, bbox_h, img_w=IMG_W, img_h=IMG_H):
    """
    Convert top-left corner bbox (x, y, w, h) to YOLO normalized format.
    Returns: (x_center, y_center, width, height) all in [0, 1].
    """
    x_center = (bbox_x + bbox_w / 2.0) / img_w
    y_center = (bbox_y + bbox_h / 2.0) / img_h
    w_norm   = bbox_w / img_w
    h_norm   = bbox_h / img_h

    # Clamp to [0, 1] — safety guard against annotation edge cases
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w_norm   = max(0.0, min(1.0, w_norm))
    h_norm   = max(0.0, min(1.0, h_norm))

    return x_center, y_center, w_norm, h_norm


def draw_verification(img_path, annotations, out_path):
    """Draw ground-truth bounding boxes on an image and save it."""
    img = cv2.imread(img_path)
    if img is None:
        return

    for _, row in annotations.iterrows():
        x1 = int(row["bbox_x"])
        y1 = int(row["bbox_y"])
        x2 = int(row["bbox_x"] + row["bbox_w"])
        y2 = int(row["bbox_y"] + row["bbox_h"])
        cx = int(row["center_x"])
        cy = int(row["center_y"])

        # Draw rectangle and center dot
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.circle(img, (cx, cy), 4, (0, 220, 0), -1)
        cv2.putText(img, "tube", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img)


def main():
    print("=" * 60)
    print("  STEP 1: Preparing YOLO Dataset  (prepare_data.py)")
    print("=" * 60)

    # ── Validate inputs ───────────────────────────────────────────
    if not os.path.exists(ANNOTATIONS_CSV):
        print(f"[ERROR] {ANNOTATIONS_CSV} not found. Run from project root.")
        sys.exit(1)
    if not os.path.isdir(IMAGES_DIR):
        print(f"[ERROR] {IMAGES_DIR}/ directory not found. Run from project root.")
        sys.exit(1)

    # ── Load CSV ──────────────────────────────────────────────────
    df = pd.read_csv(ANNOTATIONS_CSV)
    print(f"\n[OK] Loaded {len(df)} annotations across {df['image'].nunique()} images")
    print(f"     Columns: {list(df.columns)}")
    print(f"\n     Sample (first 3 rows):")
    print(df[["image", "center_x", "center_y", "bbox_x", "bbox_y",
              "bbox_w", "bbox_h"]].head(3).to_string(index=False))

    # ── Split images ─────────────────────────────────────────────
    all_images = sorted(df["image"].unique().tolist())
    random.seed(RANDOM_SEED)
    random.shuffle(all_images)

    n_test  = max(1, round(len(all_images) * TEST_RATIO))
    n_val   = max(1, round(len(all_images) * VAL_RATIO))
    n_train = len(all_images) - n_val - n_test

    test_imgs  = all_images[:n_test]
    val_imgs   = all_images[n_test : n_test + n_val]
    train_imgs = all_images[n_test + n_val :]

    print(f"\n[OK] Dataset split (seed={RANDOM_SEED}):")
    print(f"     Train : {len(train_imgs):>3} images  ({len(train_imgs)/len(all_images)*100:.0f}%)")
    print(f"     Val   : {len(val_imgs):>3} images  ({len(val_imgs)/len(all_images)*100:.0f}%)")
    print(f"     Test  : {len(test_imgs):>3} images  ({len(test_imgs)/len(all_images)*100:.0f}%)")

    # ── Create folder structure ───────────────────────────────────
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)
    print(f"\n[OK] Created yolo_dataset/ folder structure")

    # ── Copy images + write labels ────────────────────────────────
    stats       = {"train": 0, "val": 0, "test": 0, "missing": []}
    label_check = []   # collect one sample label per split for verification

    split_map = {"train": train_imgs, "val": val_imgs, "test": test_imgs}

    for split, img_list in split_map.items():
        for img_name in img_list:
            src = os.path.join(IMAGES_DIR, img_name)
            if not os.path.exists(src):
                stats["missing"].append(img_name)
                continue

            # Copy image
            dst_img = os.path.join(DATASET_DIR, "images", split, img_name)
            shutil.copy2(src, dst_img)

            # Build and write label file
            rows  = df[df["image"] == img_name]
            lines = []
            for _, row in rows.iterrows():
                xc, yc, w, h = convert_to_yolo(
                    row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]
                )
                lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            label_name = img_name.replace(".png", ".txt")
            dst_lbl    = os.path.join(DATASET_DIR, "labels", split, label_name)
            with open(dst_lbl, "w") as f:
                f.write("\n".join(lines) + "\n")

            stats[split] += 1

            # Save one sample label path per split for printout
            if stats[split] == 1:
                label_check.append((split, dst_lbl, lines[:2]))

    print(f"\n[OK] Images + labels written:")
    print(f"     Train : {stats['train']} images")
    print(f"     Val   : {stats['val']} images")
    print(f"     Test  : {stats['test']} images")
    if stats["missing"]:
        print(f"     [!] MISSING images: {stats['missing']}")

    # ── Print sample labels for verification ──────────────────────
    print(f"\n[VERIFY] Sample label files (YOLO format: class xc yc w h):")
    for split, lbl_path, sample_lines in label_check:
        print(f"\n  [{split.upper()}] {lbl_path}")
        for ln in sample_lines:
            print(f"    {ln}")

    # ── Save verification images ──────────────────────────────────
    print(f"\n[OK] Saving {N_VERIFY} verification images to {VERIFY_DIR}/")
    verify_images = train_imgs[:N_VERIFY]
    for img_name in verify_images:
        src      = os.path.join(IMAGES_DIR, img_name)
        out_path = os.path.join(VERIFY_DIR, f"verify_{img_name}")
        ann      = df[df["image"] == img_name]
        draw_verification(src, ann, out_path)
        print(f"     Saved: {out_path}")

    # ── Write dataset.yaml ────────────────────────────────────────
    yaml_abs = os.path.abspath(DATASET_DIR)
    yaml_content = f"""# YOLOv8 Dataset Config -- Microcentrifuge Tube Detection
path: {yaml_abs}

train: images/train
val:   images/val
test:  images/test

nc: 1
names:
  0: tube
"""
    yaml_path = "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"\n[OK] dataset.yaml written (absolute path for portability)")

    # ── Summary ───────────────────────────────────────────────────
    total_tubes = len(df)
    print(f"\n{'=' * 60}")
    print(f"  [DONE] Dataset preparation complete!")
    print(f"  Total annotations : {total_tubes} tubes across 70 images")
    print(f"  Average per image : {total_tubes/70:.1f} tubes")
    print(f"  Label format      : YOLO axis-aligned (class xc yc w h)")
    print(f"\n  Next step -> python src/train.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
