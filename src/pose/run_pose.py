"""
src/infer_pose.py  --  POSE STEP 3
=====================================
Runs the trained YOLOv8-Pose model on all 70 images.
Extracts bounding boxes + keypoints, computes orientation angles.

Angle formula:
    angle_deg = atan2(kp2_y - kp1_y, kp2_x - kp1_x) % 360

All results stored separately in results/pose/ to avoid
overwriting the Hybrid PCA+CNN pipeline results.

Outputs
-------
    results/pose/predictions_pose.csv

Run from project root:
    python src/infer_pose.py
"""

import os, sys, math
import cv2
import numpy as np
import pandas as pd

IMAGES_DIR   = "images"
OUTPUT_DIR   = os.path.join("results", "pose")
OUTPUT_CSV   = os.path.join(OUTPUT_DIR, "predictions_pose.csv")
CONF_THRESH  = 0.25

_WEIGHT_CANDIDATES = [
    os.path.join("runs", "pose", "tube_pose",  "weights", "best.pt"),
    os.path.join("runs", "pose", "tube_pose2", "weights", "best.pt"),
    os.path.join("runs", "pose", "runs", "pose", "tube_pose",  "weights", "best.pt"),
    os.path.join("runs", "pose", "runs", "pose", "tube_pose2", "weights", "best.pt"),
]


def find_weights():
    for p in _WEIGHT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def circular_angle(kp1, kp2):
    """Compute 0-360 deg orientation from two keypoints."""
    dx = kp2[0] - kp1[0]
    dy = kp2[1] - kp1[1]
    return math.degrees(math.atan2(dy, dx)) % 360.0


def main():
    print("=" * 60)
    print("  POSE STEP 3: Pose Inference  (infer_pose.py)")
    print("=" * 60)

    weights = find_weights()
    if weights is None:
        print("[ERROR] No trained pose model found. Run src/train_pose.py first.")
        sys.exit(1)
    print(f"[OK] Model   : {weights}")

    if not os.path.isdir(IMAGES_DIR):
        print(f"[ERROR] {IMAGES_DIR}/ not found."); sys.exit(1)

    image_files = sorted(f for f in os.listdir(IMAGES_DIR) if f.endswith(".png"))
    print(f"[OK] Images  : {len(image_files)}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(weights)

    records = []
    print(f"\n  {'#':>4}  {'Image':<40}  {'Det':>5}  {'KP-OK':>6}")
    print(f"  {'-' * 62}")

    for idx, img_name in enumerate(image_files):
        img_path = os.path.join(IMAGES_DIR, img_name)
        res = model.predict(source=img_path, conf=CONF_THRESH,
                            verbose=False, save=False)

        result   = res[0]
        n_det    = 0
        n_kp_ok  = 0

        if result.boxes is not None and result.keypoints is not None:
            boxes = result.boxes
            kps   = result.keypoints  # shape: (N, 2, 3) -- N detections, 2 kpts, (x,y,conf)

            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), \
                                  float(xyxy[2]), float(xyxy[3])
                pred_cx = (x1 + x2) / 2.0
                pred_cy = (y1 + y2) / 2.0

                kp_data = kps.data[i].cpu().numpy()  # (2, 3): x, y, visibility
                kp1 = kp_data[0]   # joint: (x, y, vis)
                kp2 = kp_data[1]   # tab:   (x, y, vis)

                kp1_x, kp1_y, kp1_vis = float(kp1[0]), float(kp1[1]), float(kp1[2])
                kp2_x, kp2_y, kp2_vis = float(kp2[0]), float(kp2[1]), float(kp2[2])

                # Compute angle if both keypoints have reasonable positions
                has_kp = (kp1_vis > 0.1 and kp2_vis > 0.1 and
                          kp1_x > 0 and kp2_x > 0)
                if has_kp:
                    angle = circular_angle((kp1_x, kp1_y), (kp2_x, kp2_y))
                    n_kp_ok += 1
                else:
                    angle = -1.0

                records.append({
                    "image":       img_name,
                    "pred_cx":     round(pred_cx, 2),
                    "pred_cy":     round(pred_cy, 2),
                    "pred_x1":     round(x1, 2),
                    "pred_y1":     round(y1, 2),
                    "pred_x2":     round(x2, 2),
                    "pred_y2":     round(y2, 2),
                    "confidence":  round(conf, 4),
                    "kp1_x":       round(kp1_x, 2),
                    "kp1_y":       round(kp1_y, 2),
                    "kp1_vis":     round(kp1_vis, 3),
                    "kp2_x":       round(kp2_x, 2),
                    "kp2_y":       round(kp2_y, 2),
                    "kp2_vis":     round(kp2_vis, 3),
                    "pred_angle_deg": round(angle, 2),
                    "has_keypoints": has_kp,
                })
                n_det += 1

        print(f"  [{idx+1:>3}]  {img_name:<40}  {n_det:>5}  {n_kp_ok:>6}")

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)

    n_kp_total = df["has_keypoints"].sum() if not df.empty else 0
    print(f"\n{'=' * 60}")
    print(f"  [DONE] {len(records)} detections across {len(image_files)} images")
    print(f"  Keypoints OK : {n_kp_total} / {len(records)}")
    print(f"  Saved to     : {OUTPUT_CSV}")
    print(f"  Next step    -> python src/evaluate_pose.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
