"""
src/prepare_pose_data.py  --  POSE STEP 1
==========================================
Converts annotations.csv into YOLOv8 Pose format.

For each annotated tube, generates TWO synthetic keypoints:
    kp1 = joint point  (opposite end from tab)
    kp2 = tab point    (direction indicated by angle_deg)

Keypoint positions derived from the ground-truth angle:
    r         = min(bbox_w, bbox_h) * 0.35
    kp2 (tab) = (cx + r*cos(theta), cy + r*sin(theta))
    kp1 (jnt) = (cx - r*cos(theta), cy - r*sin(theta))

YOLO Pose label format (one line per tube):
    class  xc  yc  w  h  kp1_x  kp1_y  kp1_vis  kp2_x  kp2_y  kp2_vis
    (all normalized 0-1;  visibility=2 means labeled+visible)

Uses the SAME 56/7/7 train/val/test split as the detection model.

Outputs
-------
    pose_dataset/images/{train,val,test}/   (symlinked to yolo_dataset images)
    pose_dataset/labels/{train,val,test}/   (new pose label .txt files)
    pose_dataset.yaml

Run from project root:
    python src/prepare_pose_data.py
"""

import os, sys, math, shutil
import numpy as np
import pandas as pd

ANNOTATIONS_CSV  = "annotations.csv"
YOLO_IMAGES_DIR  = os.path.join("yolo_dataset", "images")
VAL_LABELS_DIR   = os.path.join("yolo_dataset", "labels", "val")
TEST_LABELS_DIR  = os.path.join("yolo_dataset", "labels", "test")
POSE_DATASET_DIR = "pose_dataset"
POSE_YAML        = "pose_dataset.yaml"
IMG_W, IMG_H     = 640, 480
KP_RADIUS_FACTOR = 0.35   # fraction of min(bbox_w, bbox_h)
VISIBILITY       = 2      # 2 = labeled and visible


# -- Helpers -------------------------------------------------------------------

def get_split_images(labels_dir):
    if not os.path.isdir(labels_dir):
        return []
    return sorted(f.replace(".txt", ".png")
                  for f in os.listdir(labels_dir) if f.endswith(".txt"))


def make_keypoints(cx, cy, bbox_w, bbox_h, angle_deg):
    """
    Compute tab and joint keypoints from tube centre and orientation.

    Returns (kp1_x, kp1_y, kp2_x, kp2_y) in PIXEL coordinates.
      kp1 = joint  (hinge side)
      kp2 = tab    (open side)
    """
    r = min(bbox_w, bbox_h) * KP_RADIUS_FACTOR
    theta = math.radians(angle_deg)
    kp2_x = cx + r * math.cos(theta)   # tab
    kp2_y = cy + r * math.sin(theta)
    kp1_x = cx - r * math.cos(theta)   # joint
    kp1_y = cy - r * math.sin(theta)
    return kp1_x, kp1_y, kp2_x, kp2_y


def clamp01(v):
    return max(0.0, min(1.0, v))


def tube_to_pose_line(row, iw=IMG_W, ih=IMG_H):
    """
    Convert one CSV annotation row to a YOLO-pose label string.
    Returns None if bbox is degenerate.
    """
    cx    = row["center_x"]
    cy    = row["center_y"]
    bx    = row["bbox_x"]
    by    = row["bbox_y"]
    bw    = row["bbox_w"]
    bh    = row["bbox_h"]
    angle = row["angle_deg"]

    if bw <= 0 or bh <= 0:
        return None

    # Normalize bbox (YOLO uses centre, normalised)
    xc_n = clamp01((bx + bw / 2.0) / iw)
    yc_n = clamp01((by + bh / 2.0) / ih)
    w_n  = clamp01(bw / iw)
    h_n  = clamp01(bh / ih)

    # Keypoints
    kp1x, kp1y, kp2x, kp2y = make_keypoints(cx, cy, bw, bh, angle)

    kp1x_n = clamp01(kp1x / iw)
    kp1y_n = clamp01(kp1y / ih)
    kp2x_n = clamp01(kp2x / iw)
    kp2y_n = clamp01(kp2y / ih)

    return (f"0 {xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f} "
            f"{kp1x_n:.6f} {kp1y_n:.6f} {VISIBILITY} "
            f"{kp2x_n:.6f} {kp2y_n:.6f} {VISIBILITY}")


# -- Main ----------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  POSE STEP 1: Prepare Pose Dataset  (prepare_pose_data.py)")
    print("=" * 60)

    if not os.path.exists(ANNOTATIONS_CSV):
        print(f"[ERROR] {ANNOTATIONS_CSV} not found."); sys.exit(1)

    df = pd.read_csv(ANNOTATIONS_CSV)
    print(f"[OK] Loaded {len(df)} annotations, {df['image'].nunique()} images")

    # -- Determine splits (same as detection) ---------------------------------
    val_imgs  = get_split_images(VAL_LABELS_DIR)
    test_imgs = get_split_images(TEST_LABELS_DIR)
    all_imgs  = sorted(df["image"].unique())
    val_set   = set(val_imgs); test_set = set(test_imgs)
    train_imgs = [i for i in all_imgs if i not in val_set and i not in test_set]

    split_map = {"train": train_imgs, "val": val_imgs, "test": test_imgs}
    print(f"[OK] Splits -> train:{len(train_imgs)} val:{len(val_imgs)} test:{len(test_imgs)}")

    # -- Create directory structure -------------------------------------------
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(POSE_DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(POSE_DATASET_DIR, "labels", split), exist_ok=True)

    # -- Copy images + write pose labels --------------------------------------
    stats = {s: 0 for s in split_map}
    kp_total = 0

    for split, img_list in split_map.items():
        for img_name in img_list:
            # Copy image from yolo_dataset (already there)
            src_img = os.path.join(YOLO_IMAGES_DIR, split, img_name)
            dst_img = os.path.join(POSE_DATASET_DIR, "images", split, img_name)
            if os.path.exists(src_img) and not os.path.exists(dst_img):
                shutil.copy2(src_img, dst_img)

            # Build pose label
            rows  = df[df["image"] == img_name]
            lines = []
            for _, row in rows.iterrows():
                line = tube_to_pose_line(row)
                if line:
                    lines.append(line)
                    kp_total += 2

            label_name = img_name.replace(".png", ".txt")
            dst_lbl    = os.path.join(POSE_DATASET_DIR, "labels", split, label_name)
            with open(dst_lbl, "w") as f:
                f.write("\n".join(lines) + "\n")

            stats[split] += 1

    print(f"\n[OK] Images + pose labels written:")
    for split, n in stats.items():
        print(f"     {split:<6}: {n} images")
    print(f"     Total keypoints generated: {kp_total}")

    # -- Sample label verification --------------------------------------------
    sample_lbl = os.path.join(POSE_DATASET_DIR, "labels", "train",
                              train_imgs[0].replace(".png", ".txt"))
    print(f"\n[VERIFY] Sample label ({train_imgs[0]}):")
    with open(sample_lbl) as f:
        for line in f.readlines()[:2]:
            print(f"  {line.strip()}")

    # -- Write pose_dataset.yaml ----------------------------------------------
    abs_path = os.path.abspath(POSE_DATASET_DIR)
    yaml_content = f"""# YOLOv8 Pose Dataset -- Microcentrifuge Tube Orientation
path: {abs_path}

train: images/train
val:   images/val
test:  images/test

kpt_shape: [2, 3]   # 2 keypoints x (x, y, visibility)

nc: 1
names:
  0: tube
"""
    with open(POSE_YAML, "w") as f:
        f.write(yaml_content)
    print(f"\n[OK] {POSE_YAML} written (kpt_shape: [2,3])")

    print(f"\n{'=' * 60}")
    print(f"  [DONE] Pose dataset ready in {POSE_DATASET_DIR}/")
    print(f"  Next step -> python src/train_pose.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
