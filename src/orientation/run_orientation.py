"""
src/infer_orientation.py  --  STEP 3b (Orientation Inference)
=============================================================
Reads results/predictions.csv + original images.
Runs the hybrid PCA + CNN orientation pipeline on every detected tube.

Automatically loads the flip classifier from runs/flip_classifier/best.pt
if it exists (hybrid mode), otherwise falls back to PCA-only heuristic.

Output
------
    results/predictions_with_angles.csv
        Same rows as predictions.csv PLUS:
            pred_angle_deg   float   0-360 deg prediction (-1 if failed)
            pca_angle        float   Raw PCA axis 0-180 deg
            flip             int     0 or 1 (CNN decision)
            mode             str     'hybrid' | 'pca_heuristic' | 'failed'
            confidence       str     'high' | 'medium' | 'low'
            status           str     'ok' | 'no_contour' | ...

Run from project root:
    python src/infer_orientation.py
"""

import os
import sys
import cv2
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orient_pipeline import estimate_orientation, load_flip_model

PREDICTIONS_CSV = os.path.join("results", "predictions.csv")
OUTPUT_CSV      = os.path.join("results", "predictions_with_angles.csv")
IMAGES_DIR      = "images"
FLIP_MODEL_PT   = os.path.join("runs", "flip_classifier", "best.pt")
CROP_PADDING    = 20


def main():
    print("=" * 60)
    print("  STEP 3b: Orientation Inference  (infer_orientation.py)")
    print("=" * 60)

    if not os.path.exists(PREDICTIONS_CSV):
        print(f"[ERROR] {PREDICTIONS_CSV} not found. Run src/inference.py first.")
        sys.exit(1)
    if not os.path.isdir(IMAGES_DIR):
        print(f"[ERROR] {IMAGES_DIR}/ not found. Run from project root.")
        sys.exit(1)

    # -- Load flip classifier ------------------------------------------
    device = "cpu"
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        pass

    flip_model = load_flip_model(FLIP_MODEL_PT, device)
    if flip_model is not None:
        print(f"[OK] Flip classifier loaded from {FLIP_MODEL_PT}")
        print(f"[OK] Mode: HYBRID (PCA + CNN)  device={device}")
    else:
        print(f"[WARN] No flip classifier found at {FLIP_MODEL_PT}")
        print(f"[WARN] Mode: PCA-heuristic only  (run train_flip_classifier.py first)")

    pred_df = pd.read_csv(PREDICTIONS_CSV)
    print(f"[OK] Loaded {len(pred_df)} predictions across "
          f"{pred_df['image'].nunique()} images")

    records = []
    images  = sorted(pred_df["image"].unique())
    n_ok = n_fail = n_hybrid = n_pca = 0

    print(f"\n  {'#':>4}  {'Image':<40}  {'Tubes':>5}  {'OK':>4}  {'Fail':>4}")
    print(f"  {'-' * 62}")

    for idx, img_name in enumerate(images):
        img_path = os.path.join(IMAGES_DIR, img_name)
        if not os.path.exists(img_path):
            print(f"  [{idx+1:>3}]  {img_name:<40}  [MISSING]")
            continue

        image    = cv2.imread(img_path)
        if image is None:
            print(f"  [{idx+1:>3}]  {img_name:<40}  [UNREADABLE]")
            continue

        img_rows = pred_df[pred_df["image"] == img_name]
        img_ok = img_fail = 0

        for _, row in img_rows.iterrows():
            bbox   = (row["pred_x1"], row["pred_y1"],
                      row["pred_x2"], row["pred_y2"])
            result = estimate_orientation(image, bbox,
                                          padding=CROP_PADDING,
                                          flip_model=flip_model,
                                          device=device)
            rec = row.to_dict()
            rec["pred_angle_deg"] = result["angle_deg"]
            rec["pca_angle"]      = result["pca_angle"]
            rec["flip"]           = result["flip"]
            rec["mode"]           = result["mode"]
            rec["confidence"]     = result["confidence"]
            rec["status"]         = result["status"]
            records.append(rec)

            if result["status"] == "ok":
                img_ok += 1
                if result["mode"] == "hybrid":
                    n_hybrid += 1
                else:
                    n_pca += 1
            else:
                img_fail += 1

        n_ok   += img_ok
        n_fail += img_fail
        print(f"  [{idx+1:>3}]  {img_name:<40}  {len(img_rows):>5}  "
              f"{img_ok:>4}  {img_fail:>4}")

    out_df = pd.DataFrame(records)
    os.makedirs("results", exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    total  = n_ok + n_fail
    ok_pct = 100 * n_ok / total if total > 0 else 0.0

    print(f"\n{'=' * 60}")
    print(f"  Orientation results:")
    print(f"    Total detections : {total}")
    print(f"    Status OK        : {n_ok}  ({ok_pct:.1f}%)")
    print(f"    Status FAIL      : {n_fail}")
    if flip_model is not None:
        print(f"    Mode: hybrid     : {n_hybrid}")
    else:
        print(f"    Mode: pca-only   : {n_pca}")
    print(f"  [DONE] Saved to {OUTPUT_CSV}")
    print(f"  Next step -> python src/evaluate_orientation.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
