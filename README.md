# Microcentrifuge Tube Detection & Orientation Estimation

End-to-end computer vision pipeline for detecting microcentrifuge tube lids in overhead images and estimating their orientation angle. Built using YOLOv8, classical PCA geometry, and pose-keypoint estimation.

---

## Project Structure

```
Zeon_2/
├── images/                        # 70 raw overhead images (input)
├── annotations.csv                # Ground-truth: bbox, centre, angle_deg
├── dataset.yaml                   # YOLO detection training config
├── pose_dataset.yaml              # YOLO pose training config
├── run_all.py                     # Master pipeline runner
├── requirements.txt               # Python dependencies
│
├── src/
│   ├── detection/
│   │   ├── prepare_dataset.py     # Convert CSV → YOLO format, train/val/test split
│   │   ├── train_detector.py      # Train YOLOv8n detector
│   │   ├── run_detector.py        # Run inference on all images
│   │   ├── evaluate_detector.py   # Compute P / R / F1 / IoU
│   │   └── analyze_orientations.py# EDA on angle distributions
│   │
│   ├── orientation/               # Hybrid PCA + CNN pipeline
│   │   ├── train_flip_classifier.py # Train ResNet18 binary flip classifier
│   │   ├── run_orientation.py     # Run hybrid inference (PCA + CNN)
│   │   ├── evaluate_orientation.py# Compute angular error metrics
│   │   └── visualize_orientation.py # Draw prediction arrows on images
│   │
│   ├── pose/                      # YOLOv8-Pose pipeline
│   │   ├── prepare_pose_dataset.py# Generate keypoint labels from angle_deg
│   │   ├── train_pose.py          # Train YOLOv8n-pose model
│   │   ├── run_pose.py            # Run pose inference, compute angles
│   │   ├── evaluate_pose.py       # Compute angular error metrics
│   │   └── visualize_pose.py      # Draw keypoints + arrows on images
│   │
│   └── utils/
│       ├── orient_pipeline.py     # Core orientation engine (PCA + CNN API)
│       └── compute_all_metrics.py # Combined P/R/F1 report for all models
│
├── datasets/
│   ├── yolo_dataset/              # YOLO detection dataset (images + labels)
│   └── pose_dataset/              # YOLO pose dataset (images + keypoint labels)
│
├── runs/
│   ├── detect/                    # YOLOv8n detection model weights
│   ├── flip_classifier/           # ResNet18 flip classifier (best.pt)
│   └── pose/                      # YOLOv8n-pose model weights
│
└── results/
    ├── detection/
    │   ├── predictions.csv        # All 364 detections (bbox, confidence)
    │   ├── metrics.json           # P / R / F1 / IoU (all splits)
    │   ├── per_image_metrics.csv
    │   └── visualizations/        # Annotated images with detection boxes
    │
    ├── hybrid_orientation/
    │   ├── predictions_with_angles.csv  # Detections + predicted angles
    │   ├── metrics.json           # Angular error metrics (all splits)
    │   ├── per_tube.csv           # Per-tube angle error breakdown
    │   ├── training_curves.png    # ResNet18 loss / accuracy curves
    │   ├── worst_cases.png        # Gallery of 12 worst predictions
    │   ├── eda/                   # Angle distribution analysis plots
    │   └── visualizations/        # Arrow-annotated images
    │
    └── pose_orientation/
        ├── predictions.csv        # Detections + keypoints + angles
        ├── metrics.json           # Angular error metrics (all splits)
        ├── per_tube.csv           # Per-tube angle error breakdown
        ├── worst_cases.png        # Gallery of 12 worst predictions
        └── visualizations/        # Keypoint + arrow annotated images
```

---

## Dataset

| Property | Value |
|---|---|
| Total images | 70 overhead PNG images |
| Total annotations | 371 tube lids |
| Image dimensions | 640 × 480 px |
| Split | 56 train / 7 val / 7 test |
| Annotation format | CSV (bbox, centre, angle_deg) |

**Coordinate system:**
- Origin: top-left corner
- X increases rightward, Y increases downward
- `angle_deg = 0°` → tab points right; increases clockwise on screen
- Angle defined by direction: joint (hinge) → tab (open end)

---

## Models & Results

### Model 1 — YOLOv8n Tube Detection

**Task:** Detect and localise tube lids (bounding boxes).

| Metric | Test Set |
|---|---|
| Precision | **1.000** |
| Recall | **0.943** |
| F1 Score | **0.971** |
| Avg IoU (TP) | 0.829 |
| Position MAE | 1.53 px |

---

### Model 2 — Hybrid PCA + ResNet18 Flip Classifier

**Task:** Estimate 0–360° orientation by combining PCA axis with a learned disambiguation classifier.

**Pipeline:**
```
YOLO bbox → Crop → Edge Detection → PCA axis (0–180°)
         → ResNet18 flip classifier → Final angle (0–360°)
```

| Metric | Test Set |
|---|---|
| Flip Classifier Val Accuracy | 77.8% |
| Mean Angle Error | 64.1° |
| Median Angle Error | 57.9° |

**F1 at angle thresholds (test set):**

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| within 20° | 0.091 | 0.086 | 0.088 |
| within 30° | 0.182 | 0.171 | 0.176 |
| within 45° | 0.364 | 0.343 | **0.353** |

---

### Model 3 — YOLOv8n-Pose (Best Model)

**Task:** Predict two keypoints (joint + tab) then compute angle mathematically.

**Pipeline:**
```
Image → YOLOv8n-Pose → kp1 (joint) + kp2 (tab)
     → angle = atan2(kp2_y − kp1_y, kp2_x − kp1_x) % 360
```

| Metric | Test Set |
|---|---|
| Pose mAP50 | **0.995** |
| Mean Angle Error | **14.9°** |
| Median Angle Error | **10.2°** |

**F1 at angle thresholds (test set):**

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| within 10° | 0.472 | 0.486 | 0.479 |
| within 20° | 0.722 | 0.743 | **0.732** |
| within 30° | 0.833 | 0.857 | **0.845** |
| within 45° | 0.972 | 1.000 | **0.986** |

---

## Comparison Summary

| Method | Mean Error | Within 20° | Within 45° | F1 @ 45° |
|---|---|---|---|---|
| PCA heuristic (baseline) | ~83° | ~9% | ~27% | ~0.27 |
| Hybrid PCA + ResNet18 | 64.1° | 9.1% | 36.4% | 0.353 |
| **YOLOv8n-Pose** | **14.9°** | **74.3%** | **100%** | **0.986** |

---

## Setup & Usage

### Install dependencies
```bash
pip install ultralytics torch torchvision opencv-python pandas numpy matplotlib scikit-learn scipy
```

### Run full pipeline
```bash
python run_all.py
```

### Run individual stages
```bash
# Detection
python src/detection/prepare_dataset.py
python src/detection/train_detector.py
python src/detection/run_detector.py
python src/detection/evaluate_detector.py

# Hybrid Orientation
python src/orientation/train_flip_classifier.py
python src/orientation/run_orientation.py
python src/orientation/evaluate_orientation.py
python src/orientation/visualize_orientation.py

# Pose Orientation (best model)
python src/pose/prepare_pose_dataset.py
python src/pose/train_pose.py
python src/pose/run_pose.py
python src/pose/evaluate_pose.py
python src/pose/visualize_pose.py

# Combined metrics report
python src/utils/compute_all_metrics.py
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| YOLOv8n (nano) | 70-image dataset too small for larger models; nano prevents overfitting |
| PCA before CNN in hybrid | PCA gives strong geometric prior; CNN only resolves 180° ambiguity |
| Keypoint regression over angle regression | Avoids 0°/360° discontinuity; physically interpretable |
| Synthetic keypoints for pose | No manual keypoint labelling needed; derived from ground-truth angle |
| Same 56/7/7 split for all models | Fair, comparable test-set evaluation |

---

## Output Visualisations

**Detection** — `results/detection/visualizations/` — bounding boxes + confidence scores

**Hybrid Orientation** — `results/hybrid_orientation/visualizations/`
- Thick arrow = predicted angle (green ≤20°, amber ≤45°, red >45°)
- Thin arrow = ground truth angle

**Pose Orientation** — `results/pose_orientation/visualizations/`
- Thick arrow = predicted angle
- Thin arrow = ground truth angle
- Blue dot = joint keypoint (kp1)
- Red dot = tab keypoint (kp2)
