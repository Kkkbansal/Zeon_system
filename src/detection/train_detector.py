"""
src/train.py
=============
STEP 2 -- Fine-tune YOLOv8n on the prepared tube dataset.

Features:
  - Live per-epoch training output to terminal (loss, mAP, precision, recall)
  - Early stopping (patience=15) to prevent overfitting
  - Heavy augmentation for small dataset robustness
  - Saves best model to: runs/detect/tube_det/weights/best.pt

Run from project root:
  python src/train.py
"""

import os
import sys

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATASET_YAML = "dataset.yaml"
BASE_MODEL   = "yolov8n.pt"   # downloaded automatically on first run (~6 MB)
EPOCHS       = 100
IMG_SIZE     = 640
BATCH        = 8              # reduce to 4 if you hit memory errors
PATIENCE     = 15             # early stop: halt if no improvement for 15 epochs
PROJECT      = "runs/detect"
NAME         = "tube_det"
RANDOM_SEED  = 42
# ─────────────────────────────────────────────────────────────────────────────


def find_best_weights():
    """Return path to best.pt if it already exists from a previous run."""
    candidates = [
        os.path.join(PROJECT, NAME, "weights", "best.pt"),
        os.path.join("runs", "detect", NAME, "weights", "best.pt"),
        os.path.join("runs", "detect", "runs", "detect", NAME, "weights", "best.pt"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def main():
    print("=" * 60)
    print("  STEP 2: Training YOLOv8n  (train.py)")
    print("=" * 60)

    # ── Pre-flight checks ─────────────────────────────────────────
    if not os.path.exists(DATASET_YAML):
        print(f"[ERROR] {DATASET_YAML} not found!")
        print("        Run src/prepare_data.py first.")
        sys.exit(1)

    existing = find_best_weights()
    if existing:
        print(f"[INFO] Found existing model: {existing}")
        print(f"       Delete runs/ to retrain from scratch.")

    # ── Late import (so errors above show before YOLO loads) ──────
    from ultralytics import YOLO

    print(f"\n  Config:")
    print(f"    Base model  : {BASE_MODEL}  (auto-downloaded if needed)")
    print(f"    Dataset     : {DATASET_YAML}")
    print(f"    Epochs      : {EPOCHS}  (early stop patience={PATIENCE})")
    print(f"    Batch size  : {BATCH}")
    print(f"    Image size  : {IMG_SIZE}")
    print(f"    Seed        : {RANDOM_SEED}")
    print(f"    Output dir  : {PROJECT}/{NAME}/")
    print(f"\n{'=' * 60}")
    print(f"  Live training output starts below:")
    print(f"  Columns: Epoch | Box-loss | Cls-loss | DFL-loss | mAP50 | P | R")
    print(f"{'=' * 60}\n")

    # ── Load base model ───────────────────────────────────────────
    model = YOLO(BASE_MODEL)

    # ── Train ─────────────────────────────────────────────────────
    # verbose=True prints every epoch to terminal in real-time
    results = model.train(
        data        = DATASET_YAML,
        epochs      = EPOCHS,
        imgsz       = IMG_SIZE,
        batch       = BATCH,
        patience    = PATIENCE,
        project     = PROJECT,
        name        = NAME,
        exist_ok    = True,
        seed        = RANDOM_SEED,
        verbose     = True,        # <-- LIVE terminal output every epoch

        # Augmentation (critical for only 56 training images)
        fliplr      = 0.5,         # horizontal flip 50%
        flipud      = 0.5,         # vertical flip 50%
        degrees     = 45,          # random rotation +-45 deg
        translate   = 0.1,         # random translation +-10%
        scale       = 0.3,         # random scale +-30%
        hsv_h       = 0.015,       # hue jitter
        hsv_s       = 0.7,         # saturation jitter
        hsv_v       = 0.4,         # brightness jitter
        mosaic      = 1.0,         # mosaic (4-image composite) augmentation
        mixup       = 0.1,         # mixup blending
    )

    # ── Results summary ───────────────────────────────────────────
    best_pt = find_best_weights()
    print(f"\n{'=' * 60}")
    print(f"  [DONE] Training complete!")
    if best_pt:
        print(f"  Best model saved : {best_pt}")
    print(f"  Metrics from final validation epoch:")

    try:
        rd = results.results_dict
        print(f"    mAP50       : {rd.get('metrics/mAP50(B)',    'N/A')}")
        print(f"    mAP50-95    : {rd.get('metrics/mAP50-95(B)', 'N/A')}")
        print(f"    Precision   : {rd.get('metrics/precision(B)','N/A')}")
        print(f"    Recall      : {rd.get('metrics/recall(B)',   'N/A')}")
    except Exception:
        print(f"    (See {PROJECT}/{NAME}/results.csv for full epoch log)")

    print(f"\n  Next step -> python src/inference.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
