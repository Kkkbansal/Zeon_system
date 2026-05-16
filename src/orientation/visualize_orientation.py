"""
src/visualize_orientation.py  --  STEP 3d
==========================================
Draws predicted and ground-truth orientation arrows on all images.
Colour-codes each tube by angular error.
Also saves a failure gallery of the worst 12 predictions.

Run: python src/visualize_orientation.py
Inputs : annotations.csv + results/predictions_with_angles.csv + images/
Outputs: results/orientation_viz/
         results/worst_orientations.png
"""

import os, sys, math
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ANNOTATIONS_CSV  = "annotations.csv"
PRED_ANGLES_CSV  = os.path.join("results", "predictions_with_angles.csv")
IMAGES_DIR       = "images"
VIZ_DIR          = os.path.join("results", "orientation_viz")
WORST_GALLERY    = os.path.join("results", "worst_orientations.png")
DIST_THRESHOLD   = 25.0
IOU_THRESHOLD    = 0.30
ARROW_LEN        = 28    # pixels for drawn orientation arrow


# ── Colour thresholds ─────────────────────────────────────────────────────────
# (B, G, R) in OpenCV convention
def err_color(err):
    if err is None:     return (128, 128, 128)   # grey  — no prediction
    if err <= 20:       return (40,  200,  40)   # green — good
    if err <= 45:       return (0,   180, 255)   # amber — ok
    return              (0,    40,  240)          # red   — bad


# ── Spatial matching (same logic as evaluate.py) ──────────────────────────────

def _iou(p, g):
    px1,py1,px2,py2 = p["pred_x1"],p["pred_y1"],p["pred_x2"],p["pred_y2"]
    gx1,gy1 = g["bbox_x"],g["bbox_y"]
    gx2,gy2 = gx1+g["bbox_w"], gy1+g["bbox_h"]
    ix=max(0.0,min(px2,gx2)-max(px1,gx1))
    iy=max(0.0,min(py2,gy2)-max(py1,gy1))
    inter=ix*iy
    if inter==0: return 0.0
    union=(px2-px1)*(py2-py1)+g["bbox_w"]*g["bbox_h"]-inter
    return inter/union if union>0 else 0.0


def _dist(p, g):
    return math.sqrt((p["pred_cx"]-g["center_x"])**2+(p["pred_cy"]-g["center_y"])**2)


def _match_simple(preds, gts):
    """Returns list of (pred_idx, gt_idx) matched pairs."""
    from scipy.optimize import linear_sum_assignment
    if not preds or not gts: return []
    cost = np.full((len(preds),len(gts)),1e9)
    for i,p in enumerate(preds):
        for j,g in enumerate(gts):
            d=_dist(p,g)
            if d<=DIST_THRESHOLD and _iou(p,g)>=IOU_THRESHOLD:
                cost[i,j]=d
    ri,ci=linear_sum_assignment(cost)
    return [(r,c) for r,c in zip(ri,ci) if cost[r,c]<1e8]


# ── Draw helpers ──────────────────────────────────────────────────────────────

def draw_angle_arrow(img, cx, cy, angle_deg, length, color, thickness=2, tip_len=0.35):
    """Draw an arrow from (cx,cy) in the direction angle_deg."""
    rad = math.radians(angle_deg)
    ex  = int(cx + length * math.cos(rad))
    ey  = int(cy + length * math.sin(rad))
    cv2.arrowedLine(img, (int(cx),int(cy)), (ex,ey), color, thickness,
                    tipLength=tip_len, line_type=cv2.LINE_AA)


def draw_dashed_arrow(img, cx, cy, angle_deg, length, color, thickness=1):
    """Draw a dashed arrow (GT) as a series of short segments."""
    rad = math.radians(angle_deg)
    dx  = math.cos(rad)
    dy  = math.sin(rad)
    n_segs = 6
    seg_len = length / (2 * n_segs - 1)
    for k in range(n_segs):
        t0 = (2*k)   * seg_len
        t1 = (2*k+1) * seg_len
        p0 = (int(cx + t0*dx), int(cy + t0*dy))
        p1 = (int(cx + t1*dx), int(cy + t1*dy))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)
    # tiny arrowhead at end
    ex = int(cx + length*dx); ey = int(cy + length*dy)
    cv2.arrowedLine(img,(int(cx+0.9*length*dx),int(cy+0.9*length*dy)),
                    (ex,ey),color,thickness,tipLength=0.4,line_type=cv2.LINE_AA)


# ── Per-image visualisation ───────────────────────────────────────────────────

def visualize_image(img_name, gt_rows, pred_rows, images_dir, out_dir):
    """
    Annotate one image with detection boxes + orientation arrows.
    Returns list of (angle_err, crop_patch) for failure gallery.
    """
    img_path = os.path.join(images_dir, img_name)
    img      = cv2.imread(img_path)
    if img is None:
        return []

    matched  = _match_simple(pred_rows, gt_rows)
    matched_pi = {pi for pi,_ in matched}
    matched_gi = {gi for _,gi in matched}
    gallery_items = []

    # ── Draw matched pairs ────────────────────────────────────────────
    for pi, gi in matched:
        p = pred_rows[pi]; g = gt_rows[gi]
        pred_ang = float(p.get("pred_angle_deg",-1))
        gt_ang   = float(g["angle_deg"])
        ok       = (p.get("status","ok")=="ok") and pred_ang >= 0

        if ok:
            diff = abs(pred_ang-gt_ang)%360; err = min(diff,360-diff)
        else:
            err = None

        cx = int(p["pred_cx"]); cy = int(p["pred_cy"])
        color = err_color(err)

        # Detection box
        cv2.rectangle(img,
                      (int(p["pred_x1"]),int(p["pred_y1"])),
                      (int(p["pred_x2"]),int(p["pred_y2"])),
                      color, 2)

        # Predicted arrow (solid, longer)
        if ok:
            draw_angle_arrow(img, cx, cy, pred_ang, ARROW_LEN, color, thickness=2)
            # GT arrow (dashed, shorter, orange)
            draw_dashed_arrow(img, cx, cy, gt_ang, int(ARROW_LEN*0.75), (0,165,255), thickness=1)

        # Label
        err_str = f"{err:.0f}°" if err is not None else "fail"
        label   = f"p:{pred_ang:.0f}° g:{gt_ang:.0f}° e:{err_str}"
        cv2.putText(img, label, (int(p["pred_x1"]), max(10,int(p["pred_y1"])-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

        # Collect for failure gallery
        pad=4
        x1c=max(0,int(p["pred_x1"])-pad); y1c=max(0,int(p["pred_y1"])-pad)
        x2c=min(img.shape[1],int(p["pred_x2"])+pad)
        y2c=min(img.shape[0],int(p["pred_y2"])+pad)
        patch = cv2.resize(img[y1c:y2c,x1c:x2c], (80,80)) if y2c>y1c and x2c>x1c else None
        gallery_items.append((err if err is not None else 999, patch,
                              img_name, pred_ang, gt_ang))

    # ── Unmatched predictions (FP) ─────────────────────────────────────
    for i, p in enumerate(pred_rows):
        if i in matched_pi: continue
        cv2.rectangle(img,(int(p["pred_x1"]),int(p["pred_y1"])),
                          (int(p["pred_x2"]),int(p["pred_y2"])),(180,180,0),1)
        cv2.putText(img,"FP",(int(p["pred_x1"]),int(p["pred_y1"])-3),
                    cv2.FONT_HERSHEY_SIMPLEX,0.35,(180,180,0),1)

    # Legend
    cv2.putText(img,"GREEN<=20 AMBER<=45 RED>45",(6,img.shape[0]-8),
                cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1,cv2.LINE_AA)

    os.makedirs(out_dir,exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, img_name), img)
    return gallery_items


# ── Failure gallery ───────────────────────────────────────────────────────────

def save_failure_gallery(all_gallery_items, out_path, n=12):
    """Save worst-N predictions as a matplotlib grid."""
    # Sort by descending error, take top-n
    worst = sorted(
        [item for item in all_gallery_items if item[0] < 999],
        key=lambda x: -x[0]
    )[:n]

    if not worst:
        print("  [skip] No matched tubes for failure gallery.")
        return

    cols = 4; rows = math.ceil(len(worst)/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*2.5, rows*2.8))
    fig.suptitle("Worst Orientation Predictions (highest angular error)",
                 fontsize=12, fontweight="bold")
    axes = np.array(axes).flatten()

    for ax in axes:
        ax.axis("off")

    for idx,(err,patch,img_name,pred_ang,gt_ang) in enumerate(worst):
        ax = axes[idx]
        if patch is not None:
            ax.imshow(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
        ax.set_title(f"err={err:.0f}°\np={pred_ang:.0f}° g={gt_ang:.0f}°",
                     fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  [saved] {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("  STEP 3d: Orientation Visualisation (visualize_orientation.py)")
    print("="*60)

    for path,name in [(ANNOTATIONS_CSV,"annotations.csv"),
                      (PRED_ANGLES_CSV,"predictions_with_angles.csv")]:
        if not os.path.exists(path):
            print(f"[ERROR] {name} not found."); sys.exit(1)

    gt_df   = pd.read_csv(ANNOTATIONS_CSV)
    pred_df = pd.read_csv(PRED_ANGLES_CSV)
    images  = sorted(gt_df["image"].unique())
    print(f"[OK] {len(gt_df)} GT tubes | {len(pred_df)} predictions | {len(images)} images")
    print(f"  Saving annotated images to {VIZ_DIR}/\n")

    all_gallery = []
    for idx, img_name in enumerate(images):
        gt_rows   = gt_df[gt_df["image"]==img_name].to_dict("records")
        pred_rows = pred_df[pred_df["image"]==img_name].to_dict("records")
        items     = visualize_image(img_name, gt_rows, pred_rows, IMAGES_DIR, VIZ_DIR)
        all_gallery.extend(items)
        print(f"  [{idx+1:>3}] {img_name}  ({len(gt_rows)} GT, {len(pred_rows)} pred)")

    print(f"\n  Saving failure gallery (worst 12) ...")
    save_failure_gallery(all_gallery, WORST_GALLERY, n=12)

    print(f"\n{'='*60}")
    print(f"  [DONE] Visualisations saved to {VIZ_DIR}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
