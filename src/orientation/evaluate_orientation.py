"""
src/evaluate_orientation.py  --  STEP 3c
=========================================
Computes angular accuracy. Run: python src/evaluate_orientation.py
Inputs : annotations.csv + results/predictions_with_angles.csv
Outputs: results/orientation_metrics.json + results/per_tube_orientation.csv
"""

import os, sys, json, math
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ANNOTATIONS_CSV = "annotations.csv"
PRED_ANGLES_CSV = os.path.join("results", "predictions_with_angles.csv")
METRICS_JSON    = os.path.join("results", "orientation_metrics.json")
PER_TUBE_CSV    = os.path.join("results", "per_tube_orientation.csv")
VAL_LABELS_DIR  = os.path.join("yolo_dataset", "labels", "val")
TEST_LABELS_DIR = os.path.join("yolo_dataset", "labels", "test")
DIST_THRESHOLD  = 25.0
IOU_THRESHOLD   = 0.30


def _iou(p, g):
    px1,py1,px2,py2 = p["pred_x1"],p["pred_y1"],p["pred_x2"],p["pred_y2"]
    gx1,gy1 = g["bbox_x"],g["bbox_y"]
    gx2,gy2 = gx1+g["bbox_w"], gy1+g["bbox_h"]
    ix = max(0.0, min(px2,gx2)-max(px1,gx1))
    iy = max(0.0, min(py2,gy2)-max(py1,gy1))
    inter = ix*iy
    if inter == 0: return 0.0
    union = (px2-px1)*(py2-py1)+g["bbox_w"]*g["bbox_h"]-inter
    return inter/union if union > 0 else 0.0


def _dist(p, g):
    return math.sqrt((p["pred_cx"]-g["center_x"])**2+(p["pred_cy"]-g["center_y"])**2)


def _match(preds, gts):
    if not preds and not gts: return [], [], []
    if not preds: return [], [], list(range(len(gts)))
    if not gts:   return [], list(range(len(preds))), []
    cost = np.full((len(preds),len(gts)), 1e9)
    for i,p in enumerate(preds):
        for j,g in enumerate(gts):
            d = _dist(p,g)
            if d <= DIST_THRESHOLD and _iou(p,g) >= IOU_THRESHOLD:
                cost[i,j] = d
    ri,ci = linear_sum_assignment(cost)
    matched,mp,mg = [],[],[]
    mp_set,mg_set = set(),set()
    for r,c in zip(ri,ci):
        if cost[r,c] < 1e8:
            matched.append((r,c)); mp_set.add(r); mg_set.add(c)
    fp = [i for i in range(len(preds)) if i not in mp_set]
    fn = [j for j in range(len(gts))  if j not in mg_set]
    return matched, fp, fn


def circular_err(pred, gt):
    diff = abs(pred - gt) % 360.0
    return min(diff, 360.0 - diff)


def get_split_images(labels_dir):
    if not os.path.isdir(labels_dir): return []
    return sorted(f.replace(".txt",".png") for f in os.listdir(labels_dir) if f.endswith(".txt"))


def eval_split(image_list, gt_df, pred_df, label):
    errors, tube_rows = [], []
    for img in image_list:
        g_rows = gt_df[gt_df["image"]==img].to_dict("records")
        p_rows = pred_df[pred_df["image"]==img].to_dict("records")
        matched, _, _ = _match(p_rows, g_rows)
        for pi,gi in matched:
            p,g = p_rows[pi], g_rows[gi]
            pred_ang = p.get("pred_angle_deg", -1.0)
            gt_ang   = g["angle_deg"]
            ok       = (p.get("status","ok")=="ok") and (float(pred_ang) >= 0)
            err      = circular_err(float(pred_ang), float(gt_ang)) if ok else None
            sp       = "axis_aligned" if abs(g.get("bbox_rotation",0))<1 else "rotated_box"
            tube_rows.append({
                "image":img,"split":label,
                "pred_cx":p["pred_cx"],"pred_cy":p["pred_cy"],
                "gt_angle":round(float(gt_ang),2),
                "pred_angle":round(float(pred_ang),2) if ok else -1.0,
                "angle_err":round(err,2) if err is not None else None,
                "confidence":p.get("confidence",""),
                "status":p.get("status",""),"sub_pop":sp,
            })
            if err is not None: errors.append(err)

    if errors:
        arr = np.array(errors)
        s = {
            "split":label,"n_images":len(image_list),"n_matched":len(errors),
            "mean_err_deg":  round(float(np.mean(arr)),2),
            "median_err_deg":round(float(np.median(arr)),2),
            "std_err_deg":   round(float(np.std(arr)),2),
            "pct_within_10": round(100*float(np.mean(arr<=10)),1),
            "pct_within_20": round(100*float(np.mean(arr<=20)),1),
            "pct_within_30": round(100*float(np.mean(arr<=30)),1),
            "pct_within_45": round(100*float(np.mean(arr<=45)),1),
            "max_err_deg":   round(float(np.max(arr)),2),
        }
    else:
        s = {"split":label,"n_images":len(image_list),"n_matched":0,"mean_err_deg":None}
    return s, tube_rows


def print_summary(s):
    if s.get("mean_err_deg") is None:
        print(f"\n  [{s['split']}]  No matched tubes."); return
    print(f"\n{'='*60}")
    print(f"  {s['split']}")
    print(f"{'='*60}")
    print(f"  Images          : {s['n_images']}")
    print(f"  Matched tubes   : {s['n_matched']}")
    print(f"  Mean Angle Err  : {s['mean_err_deg']:.2f}°")
    print(f"  Median Angle Err: {s['median_err_deg']:.2f}°")
    print(f"  Std Dev         : {s['std_err_deg']:.2f}°")
    print(f"  % within  10°   : {s['pct_within_10']:.1f}%")
    print(f"  % within  20°   : {s['pct_within_20']:.1f}%")
    print(f"  % within  30°   : {s['pct_within_30']:.1f}%")
    print(f"  % within  45°   : {s['pct_within_45']:.1f}%")
    print(f"  Max Error       : {s['max_err_deg']:.2f}°")


def sub_pop_breakdown(tube_rows):
    df = pd.DataFrame(tube_rows)
    df = df[df["angle_err"].notna()]
    if df.empty: return {}
    out = {}
    for sp,grp in df.groupby("sub_pop"):
        arr = grp["angle_err"].values.astype(float)
        out[sp] = {"n":int(len(arr)),
                   "mean_err_deg":round(float(np.mean(arr)),2),
                   "pct_within_20":round(100*float(np.mean(arr<=20)),1)}
    return out


def main():
    print("="*60)
    print("  STEP 3c: Orientation Evaluation  (evaluate_orientation.py)")
    print("="*60)
    for path,name in [(ANNOTATIONS_CSV,"annotations.csv"),
                      (PRED_ANGLES_CSV,"predictions_with_angles.csv")]:
        if not os.path.exists(path):
            print(f"[ERROR] {name} not found."); sys.exit(1)

    gt_df   = pd.read_csv(ANNOTATIONS_CSV)
    pred_df = pd.read_csv(PRED_ANGLES_CSV)
    print(f"[OK] GT: {len(gt_df)} tubes | Predictions+angles: {len(pred_df)}")

    val_imgs   = get_split_images(VAL_LABELS_DIR)
    test_imgs  = get_split_images(TEST_LABELS_DIR)
    all_imgs   = sorted(gt_df["image"].unique())
    val_set    = set(val_imgs); test_set = set(test_imgs)
    train_imgs = [i for i in all_imgs if i not in val_set and i not in test_set]
    print(f"[OK] Splits -> train:{len(train_imgs)} val:{len(val_imgs)} test:{len(test_imgs)}")

    test_s, test_rows   = eval_split(test_imgs,  gt_df, pred_df, "TEST SET (held-out -- report these)")
    val_s,  val_rows    = eval_split(val_imgs,   gt_df, pred_df, "VALIDATION SET")
    train_s,train_rows  = eval_split(train_imgs, gt_df, pred_df, "TRAIN SET (seen -- do not report)")
    all_s,  all_rows    = eval_split(all_imgs,   gt_df, pred_df, "ALL 70 IMAGES")

    for s in [test_s, val_s, train_s, all_s]:
        print_summary(s)

    sp_breakdown = sub_pop_breakdown(test_rows)
    if sp_breakdown:
        print(f"\n{'='*60}")
        print(f"  SUB-POPULATION BREAKDOWN (Test Set)")
        print(f"{'='*60}")
        for sp,info in sp_breakdown.items():
            print(f"  {sp:<15}  n={info['n']:>3}  MeanErr={info['mean_err_deg']:.1f}°  "
                  f"Within20°={info['pct_within_20']:.0f}%")

    os.makedirs("results", exist_ok=True)
    with open(METRICS_JSON,"w") as f:
        json.dump({"NOTE":"Use test_set metrics for reporting.",
                   "test_set":test_s,"validation_set":val_s,
                   "train_set":train_s,"all_70_images":all_s,
                   "sub_pop_breakdown_test":sp_breakdown},f,indent=2)
    print(f"\n[OK] {METRICS_JSON}")

    all_tube_rows = test_rows + val_rows + train_rows
    pd.DataFrame(all_tube_rows).to_csv(PER_TUBE_CSV, index=False)
    print(f"[OK] {PER_TUBE_CSV}")

    print(f"\n{'='*60}")
    print(f"  [DONE] Report these (test_set -- {len(test_imgs)} held-out images):")
    if test_s.get("mean_err_deg") is not None:
        print(f"    Mean Angle Error : {test_s['mean_err_deg']:.2f}°")
        print(f"    Median Error     : {test_s['median_err_deg']:.2f}°")
        print(f"    % within 20°     : {test_s['pct_within_20']:.1f}%")
        print(f"    % within 30°     : {test_s['pct_within_30']:.1f}%")
    print(f"  Next step -> python src/visualize_orientation.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
