"""
src/train_pose.py  --  POSE STEP 2
====================================
Trains YOLOv8n-pose to simultaneously detect tubes and predict
two keypoints:
    kp1 = joint (hinge) point
    kp2 = tab   (open)  point

The orientation angle is then derived mathematically as:
    angle = atan2(kp2_y - kp1_y, kp2_x - kp1_x)

Run from project root:
    python src/train_pose.py
"""

import os, sys

POSE_YAML    = "pose_dataset.yaml"
MODEL_NAME   = "yolov8n-pose.pt"   # n=fast; swap to yolov8s-pose.pt for +accuracy
PROJECT_DIR  = os.path.join("runs", "pose")
RUN_NAME     = "tube_pose"
EPOCHS       = 100
IMG_SIZE     = 640
BATCH        = 16
PATIENCE     = 20    # early stopping
WORKERS      = 0     # 0 = no multiprocessing (safe on Windows)


def main():
    print("=" * 60)
    print("  POSE STEP 2: Training YOLOv8 Pose  (train_pose.py)")
    print("=" * 60)

    if not os.path.exists(POSE_YAML):
        print(f"[ERROR] {POSE_YAML} not found. Run prepare_pose_data.py first.")
        sys.exit(1)

    from ultralytics import YOLO

    print(f"[OK] Base model   : {MODEL_NAME}")
    print(f"[OK] Dataset YAML : {POSE_YAML}")
    print(f"[OK] Epochs       : {EPOCHS}  (early stop patience={PATIENCE})")
    print(f"[OK] Image size   : {IMG_SIZE}")
    print(f"[OK] Batch size   : {BATCH}")
    print(f"[OK] Output dir   : {PROJECT_DIR}/{RUN_NAME}")
    print()

    model = YOLO(MODEL_NAME)

    results = model.train(
        data      = POSE_YAML,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH,
        patience  = PATIENCE,
        workers   = WORKERS,
        project   = PROJECT_DIR,
        name      = RUN_NAME,
        exist_ok  = True,
        # Augmentation -- moderate for small dataset
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.3,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,
        verbose=True,
    )

    best_pt = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")
    print(f"\n{'=' * 60}")
    print(f"  [DONE] Training complete!")
    print(f"  Best model : {best_pt}")
    print(f"  Next step  -> python src/infer_pose.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
