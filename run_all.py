"""
run_all.py -- Master Pipeline Runner
Runs all steps in order including orientation detection.

Usage:
  python run_all.py                    -- run all steps
  python run_all.py --skip-train       -- skip training (use existing model)
  python run_all.py --only-eval        -- run inference + evaluate only
  python run_all.py --only-orientation -- run orientation steps only (3b-3d)

Run from project root (Zeon_2/).
"""

import os
import sys
import subprocess
import time

STEPS = [
    ("src/prepare_data.py",         "Step 1:  Prepare Dataset"),
    ("src/train.py",                "Step 2:  Train YOLOv8n  (live output)"),
    ("src/inference.py",            "Step 3:  Run Inference  (detection)"),
    ("src/evaluate.py",             "Step 4:  Evaluate Detection Metrics"),
    ("src/analyze_orientations.py", "Step 3b: Orientation EDA"),
    ("src/infer_orientation.py",    "Step 3c: Orientation Inference"),
    ("src/evaluate_orientation.py", "Step 3d: Orientation Evaluation"),
    ("src/visualize_orientation.py","Step 3e: Orientation Visualisation"),
]


def run_step(script, label):
    print(f"\n{'#' * 60}")
    print(f"  >> {label}")
    print(f"{'#' * 60}\n")
    t0     = time.time()
    result = subprocess.run([sys.executable, script], check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[FAILED] {label}  (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n  [OK] {label} -- done in {elapsed:.1f}s")


if __name__ == "__main__":
    args             = sys.argv[1:]
    skip_train       = "--skip-train"       in args
    only_eval        = "--only-eval"        in args
    only_orientation = "--only-orientation" in args

    print("=" * 60)
    print("  Microcentrifuge Tube Detection + Orientation -- Full Pipeline")
    print("=" * 60)

    ORIENT_SCRIPTS = {"analyze_orientation", "infer_orientation",
                      "evaluate_orientation", "visualize_orientation"}
    DETECT_SCRIPTS = {"prepare", "train", "inference", "evaluate"}

    for script, label in STEPS:
        script_base = os.path.basename(script).replace(".py","")
        is_orient   = any(k in script_base for k in ORIENT_SCRIPTS)
        is_detect   = any(k in script_base for k in DETECT_SCRIPTS)

        if only_orientation and not is_orient:
            print(f"\n[SKIP] {label}")
            continue
        if only_eval and ("prepare" in script or "train" in script):
            print(f"\n[SKIP] {label}")
            continue
        if skip_train and "train" in script and "orientation" not in script:
            print(f"\n[SKIP] {label}")
            continue
        run_step(script, label)

    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete!")
    print(f"  --- DETECTION ---")
    print(f"  results/predictions.csv            -- all detections")
    print(f"  results/metrics.json               -- Precision / Recall / F1")
    print(f"  results/per_image_metrics.csv      -- per-image breakdown")
    print(f"  results/visualizations/            -- annotated images")
    print(f"  --- ORIENTATION ---")
    print(f"  results/predictions_with_angles.csv -- detections + angles")
    print(f"  results/orientation_metrics.json    -- angular error metrics")
    print(f"  results/per_tube_orientation.csv    -- per-tube breakdown")
    print(f"  results/orientation_viz/            -- arrow-overlay images")
    print(f"  results/worst_orientations.png      -- failure gallery")
    print(f"  results/orientation_eda/            -- EDA plots")
    print(f"{'=' * 60}\n")
