"""
src/evaluate.py  --  STEP 4
Evaluate detection performance against ground truth.

Matching: Hungarian algorithm -- TP if dist <= 25px AND IoU >= 0.30
Metrics:  Precision, Recall, F1, Position MAE
Saves:    results/metrics.json  and  results/per_image_metrics.csv

Run from project root: python src/evaluate.py
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ANNOTATIONS_CSV = "annotations.csv"
PREDICTIONS_CSV = os.path.join("results", "predictions.csv")
METRICS_JSON    = os.path.join("results", "metrics.json")
PER_IMAGE_CSV   = os.path.join("results", "per_image_metrics.csv")
VAL_LABELS_DIR  = os.path.join("yolo_dataset", "labels", "val")
TEST_LABELS_DIR = os.path.join("yolo_dataset", "labels", "test")
DIST_THRESHOLD  = 25.0   # pixels
IOU_THRESHOLD   = 0.30


def get_split_images(labels_dir):
    if not os.path.isdir(labels_dir):
        return []
    return sorted(f.replace(".txt", ".png")
                  for f in os.listdir(labels_dir) if f.endswith(".txt"))


def compute_iou(p, g):
    px1, py1, px2, py2 = p["pred_x1"], p["pred_y1"], p["pred_x2"], p["pred_y2"]
    gx1 = g["bbox_x"];  gy1 = g["bbox_y"]
    gx2 = g["bbox_x"] + g["bbox_w"];  gy2 = g["bbox_y"] + g["bbox_h"]
    ix  = max(0.0, min(px2, gx2) - max(px1, gx1))
    iy  = max(0.0, min(py2, gy2) - max(py1, gy1))
    inter = ix * iy
    if inter == 0:
        return 0.0
    union = (px2-px1)*(py2-py1) + g["bbox_w"]*g["bbox_h"] - inter
    return inter / union if union > 0 else 0.0


def dist(p, g):
    return math.sqrt((p["pred_cx"]-g["center_x"])**2 +
                     (p["pred_cy"]-g["center_y"])**2)


def match(preds, gts):
    if not preds and not gts:
        return [], [], []
    if not preds:
        return [], [], list(range(len(gts)))
    if not gts:
        return [], list(range(len(preds))), []
    cost = np.full((len(preds), len(gts)), 1e9)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            d = dist(p, g)
            if d <= DIST_THRESHOLD and compute_iou(p, g) >= IOU_THRESHOLD:
                cost[i, j] = d
    ri, ci = linear_sum_assignment(cost)
    matched, mp, mg = [], set(), set()
    for r, c in zip(ri, ci):
        if cost[r, c] < 1e8:
            matched.append((r, c, cost[r, c], compute_iou(preds[r], gts[c])))
            mp.add(r); mg.add(c)
    fp = [i for i in range(len(preds)) if i not in mp]
    fn = [j for j in range(len(gts))  if j not in mg]
    return matched, fp, fn


def eval_split(image_list, gt_df, pred_df, label):
    tp = fp = fn = 0
    dists, ious, rows = [], [], []
    for img in image_list:
        g_rows = gt_df[gt_df["image"] == img].to_dict("records")
        p_rows = pred_df[pred_df["image"] == img].to_dict("records")
        matched, fp_ids, fn_ids = match(p_rows, g_rows)
        tp += len(matched); fp += len(fp_ids); fn += len(fn_ids)
        img_ious = []
        for pi, gi, d, iou in matched:
            dists.append(d); ious.append(iou); img_ious.append(iou)
        rows.append({
            "image":    img, "split": label,
            "gt":       len(g_rows), "pred": len(p_rows),
            "TP":       len(matched), "FP": len(fp_ids), "FN": len(fn_ids),
            "avg_iou":  round(float(np.mean(img_ious)), 4) if img_ious else None,
            "avg_dist": round(float(np.mean([m[2] for m in matched])), 2)
                        if matched else None,
        })
    prec = tp/(tp+fp) if (tp+fp) > 0 else 0.0
    rec  = tp/(tp+fn) if (tp+fn) > 0 else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
    mae  = float(np.mean(dists)) if dists else None
    aiou = float(np.mean(ious))  if ious  else None

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Images  : {len(image_list)}   "
          f"GT tubes: {sum(r['gt'] for r in rows)}   "
          f"Predicted: {sum(r['pred'] for r in rows)}")
    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision    : {prec:.4f}")
    print(f"  Recall       : {rec:.4f}")
    print(f"  F1 Score     : {f1:.4f}")
    if mae  is not None: print(f"  Position MAE : {mae:.2f} px")
    if aiou is not None: print(f"  Avg IoU (TP) : {aiou:.4f}")

    return {
        "split": label, "n_images": len(image_list),
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision":  round(prec, 4),
        "recall":     round(rec,  4),
        "f1_score":   round(f1,   4),
        "position_mae_px": round(mae,  2) if mae  is not None else None,
        "avg_iou_tp":      round(aiou, 4) if aiou is not None else None,
    }, rows


def main():
    print("=" * 60)
    print("  STEP 4: Evaluating Performance  (evaluate.py)")
    print("=" * 60)

    for path, name in [(ANNOTATIONS_CSV, "annotations.csv"),
                       (PREDICTIONS_CSV, "predictions.csv")]:
        if not os.path.exists(path):
            print(f"[ERROR] {name} not found.")
            sys.exit(1)

    gt_df   = pd.read_csv(ANNOTATIONS_CSV)
    pred_df = pd.read_csv(PREDICTIONS_CSV)
    print(f"[OK] GT: {len(gt_df)} tubes | Predictions: {len(pred_df)}")
    print(f"[OK] Match rule: dist <= {DIST_THRESHOLD}px  AND  IoU >= {IOU_THRESHOLD}")

    val_imgs  = get_split_images(VAL_LABELS_DIR)
    test_imgs = get_split_images(TEST_LABELS_DIR)
    all_imgs  = sorted(gt_df["image"].unique())
    val_set   = set(val_imgs); test_set = set(test_imgs)
    train_imgs = [i for i in all_imgs if i not in val_set and i not in test_set]

    print(f"[OK] Splits -> train:{len(train_imgs)}  val:{len(val_imgs)}  test:{len(test_imgs)}")

    test_m,  test_rows  = eval_split(test_imgs,  gt_df, pred_df,
                                     "TEST SET  (held-out -- report these)")
    val_m,   val_rows   = eval_split(val_imgs,   gt_df, pred_df, "VALIDATION SET")
    train_m, train_rows = eval_split(train_imgs, gt_df, pred_df,
                                     "TRAIN SET  (seen -- do not report)")
    all_m,   all_rows   = eval_split(all_imgs,   gt_df, pred_df, "ALL 70 IMAGES")

    gap = abs(train_m["f1_score"] - test_m["f1_score"])
    print(f"\n{'=' * 60}")
    print(f"  OVERFITTING CHECK  (Train vs Test F1 gap: {gap:.4f})", end="  ")
    if gap < 0.05:   print("[OK] Good generalisation")
    elif gap < 0.10: print("[WARN] Some overfitting")
    else:            print("[FAIL] Large overfit gap")

    os.makedirs("results", exist_ok=True)
    with open(METRICS_JSON, "w") as f:
        json.dump({
            "NOTE":           "Use test_set metrics for reporting.",
            "test_set":       test_m,
            "validation_set": val_m,
            "train_set":      train_m,
            "all_70_images":  all_m,
        }, f, indent=2)

    all_rows_df = pd.DataFrame(test_rows + val_rows + train_rows + all_rows)
    all_rows_df.drop_duplicates(subset=["image", "split"]).to_csv(
        PER_IMAGE_CSV, index=False)

    print(f"\n[OK] {METRICS_JSON}")
    print(f"[OK] {PER_IMAGE_CSV}")
    print(f"\n{'=' * 60}")
    print(f"  [DONE] Report these (test_set -- 7 held-out images):")
    print(f"    Precision    : {test_m['precision']}")
    print(f"    Recall       : {test_m['recall']}")
    print(f"    F1 Score     : {test_m['f1_score']}")
    pos = test_m.get("position_mae_px")
    print(f"    Position MAE : {pos} px" if pos else "    Position MAE : N/A")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
