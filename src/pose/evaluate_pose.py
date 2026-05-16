"""
src/evaluate_pose.py  --  POSE STEP 4
Run: python src/evaluate_pose.py
Inputs : annotations.csv + results/pose/predictions_pose.csv
Outputs: results/pose/orientation_metrics_pose.json + per_tube_orientation_pose.csv
"""
import os,sys,math,json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ANNOTATIONS_CSV="annotations.csv"
PRED_CSV=os.path.join("results","pose","predictions_pose.csv")
OUTPUT_DIR=os.path.join("results","pose")
METRICS_JSON=os.path.join(OUTPUT_DIR,"orientation_metrics_pose.json")
PER_TUBE_CSV=os.path.join(OUTPUT_DIR,"per_tube_orientation_pose.csv")
VAL_LABELS_DIR=os.path.join("yolo_dataset","labels","val")
TEST_LABELS_DIR=os.path.join("yolo_dataset","labels","test")
DIST_THRESHOLD=25.0; IOU_THRESHOLD=0.30

def _iou(p,g):
    px1,py1,px2,py2=p["pred_x1"],p["pred_y1"],p["pred_x2"],p["pred_y2"]
    gx1,gy1=g["bbox_x"],g["bbox_y"]; gx2,gy2=gx1+g["bbox_w"],gy1+g["bbox_h"]
    ix=max(0.,min(px2,gx2)-max(px1,gx1)); iy=max(0.,min(py2,gy2)-max(py1,gy1))
    inter=ix*iy
    if inter==0: return 0.
    union=(px2-px1)*(py2-py1)+g["bbox_w"]*g["bbox_h"]-inter
    return inter/union if union>0 else 0.

def _dist(p,g):
    return math.sqrt((p["pred_cx"]-g["center_x"])**2+(p["pred_cy"]-g["center_y"])**2)

def _match(preds,gts):
    if not preds or not gts: return []
    cost=np.full((len(preds),len(gts)),1e9)
    for i,p in enumerate(preds):
        for j,g in enumerate(gts):
            d=_dist(p,g)
            if d<=DIST_THRESHOLD and _iou(p,g)>=IOU_THRESHOLD: cost[i,j]=d
    ri,ci=linear_sum_assignment(cost)
    return [(r,c) for r,c in zip(ri,ci) if cost[r,c]<1e8]

def circular_err(pred,gt):
    diff=abs(pred-gt)%360.; return min(diff,360.-diff)

def get_split_images(d):
    if not os.path.isdir(d): return []
    return sorted(f.replace(".txt",".png") for f in os.listdir(d) if f.endswith(".txt"))

def eval_split(image_list,gt_df,pred_df,label):
    errors,tube_rows=[],[]
    for img in image_list:
        g_rows=gt_df[gt_df["image"]==img].to_dict("records")
        p_rows=pred_df[pred_df["image"]==img].to_dict("records")
        for pi,gi in _match(p_rows,g_rows):
            p,g=p_rows[pi],g_rows[gi]
            pred_ang=float(p.get("pred_angle_deg",-1)); gt_ang=float(g["angle_deg"])
            ok=bool(p.get("has_keypoints",False)) and pred_ang>=0
            err=circular_err(pred_ang,gt_ang) if ok else None
            sp="axis_aligned" if abs(g.get("bbox_rotation",0))<1 else "rotated_box"
            tube_rows.append({"image":img,"split":label,"pred_cx":p["pred_cx"],"pred_cy":p["pred_cy"],
                "gt_angle":round(gt_ang,2),"pred_angle":round(pred_ang,2) if ok else -1.,
                "angle_err":round(err,2) if err is not None else None,
                "has_keypoints":p.get("has_keypoints",False),"sub_pop":sp})
            if err is not None: errors.append(err)
    if errors:
        arr=np.array(errors)
        s={"split":label,"n_images":len(image_list),"n_matched":len(errors),
           "mean_err_deg":round(float(np.mean(arr)),2),"median_err_deg":round(float(np.median(arr)),2),
           "std_err_deg":round(float(np.std(arr)),2),
           "pct_within_10":round(100*float(np.mean(arr<=10)),1),
           "pct_within_20":round(100*float(np.mean(arr<=20)),1),
           "pct_within_30":round(100*float(np.mean(arr<=30)),1),
           "pct_within_45":round(100*float(np.mean(arr<=45)),1),
           "max_err_deg":round(float(np.max(arr)),2)}
    else:
        s={"split":label,"n_images":len(image_list),"n_matched":0,"mean_err_deg":None}
    return s,tube_rows

def print_summary(s):
    if s.get("mean_err_deg") is None:
        print(f"\n  [{s['split']}]  No matched tubes."); return
    print(f"\n{'='*60}\n  {s['split']}\n{'='*60}")
    print(f"  Images          : {s['n_images']}")
    print(f"  Matched tubes   : {s['n_matched']}")
    print(f"  Mean Angle Err  : {s['mean_err_deg']:.2f} deg")
    print(f"  Median Angle Err: {s['median_err_deg']:.2f} deg")
    print(f"  Std Dev         : {s['std_err_deg']:.2f} deg")
    print(f"  % within 10 deg : {s['pct_within_10']:.1f}%")
    print(f"  % within 20 deg : {s['pct_within_20']:.1f}%")
    print(f"  % within 30 deg : {s['pct_within_30']:.1f}%")
    print(f"  % within 45 deg : {s['pct_within_45']:.1f}%")
    print(f"  Max Error       : {s['max_err_deg']:.2f} deg")

def main():
    print("="*60); print("  POSE STEP 4: Evaluate Pose Model"); print("="*60)
    for path,name in [(ANNOTATIONS_CSV,"annotations.csv"),(PRED_CSV,"predictions_pose.csv")]:
        if not os.path.exists(path): print(f"[ERROR] {name} not found."); sys.exit(1)
    gt_df=pd.read_csv(ANNOTATIONS_CSV); pred_df=pd.read_csv(PRED_CSV)
    print(f"[OK] GT:{len(gt_df)} | Pose preds:{len(pred_df)}")
    val_imgs=get_split_images(VAL_LABELS_DIR); test_imgs=get_split_images(TEST_LABELS_DIR)
    all_imgs=sorted(gt_df["image"].unique())
    train_imgs=[i for i in all_imgs if i not in set(val_imgs) and i not in set(test_imgs)]
    test_s,test_rows=eval_split(test_imgs,gt_df,pred_df,"TEST SET (held-out -- report these)")
    val_s,val_rows=eval_split(val_imgs,gt_df,pred_df,"VALIDATION SET")
    train_s,train_rows=eval_split(train_imgs,gt_df,pred_df,"TRAIN SET (seen -- do not report)")
    all_s,all_rows=eval_split(all_imgs,gt_df,pred_df,"ALL 70 IMAGES")
    for s in [test_s,val_s,train_s,all_s]: print_summary(s)
    sp={}
    df=pd.DataFrame(test_rows); df=df[df["angle_err"].notna()]
    if not df.empty:
        print(f"\n{'='*60}\n  SUB-POPULATION BREAKDOWN (Test Set)\n{'='*60}")
        for spname,grp in df.groupby("sub_pop"):
            arr=grp["angle_err"].values.astype(float)
            sp[spname]={"n":int(len(arr)),"mean_err_deg":round(float(np.mean(arr)),2),
                        "pct_within_20":round(100*float(np.mean(arr<=20)),1)}
            print(f"  {spname:<15} n={sp[spname]['n']:>3}  MeanErr={sp[spname]['mean_err_deg']:.1f} deg  "
                  f"Within20deg={sp[spname]['pct_within_20']:.0f}%")
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    with open(METRICS_JSON,"w") as f:
        json.dump({"NOTE":"YOLOv8n-Pose model. Use test_set for reporting.","model":"YOLOv8n-Pose",
                   "test_set":test_s,"validation_set":val_s,"train_set":train_s,
                   "all_70_images":all_s,"sub_pop_breakdown_test":sp},f,indent=2)
    pd.DataFrame(test_rows+val_rows+train_rows).to_csv(PER_TUBE_CSV,index=False)
    print(f"\n[OK] {METRICS_JSON}\n[OK] {PER_TUBE_CSV}")
    print(f"\n{'='*60}\n  [DONE] POSE MODEL -- Report these (test set {len(test_imgs)} images):")
    if test_s.get("mean_err_deg") is not None:
        print(f"    Mean Angle Error : {test_s['mean_err_deg']:.2f} deg")
        print(f"    Median Error     : {test_s['median_err_deg']:.2f} deg")
        print(f"    % within 20 deg  : {test_s['pct_within_20']:.1f}%")
    print(f"  Next step -> python src/visualize_pose.py\n{'='*60}\n")

if __name__=="__main__": main()
