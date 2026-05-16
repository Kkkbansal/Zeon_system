"""
src/visualize_pose.py  --  POSE STEP 5
Run: python src/visualize_pose.py
Draws predicted keypoints + orientation arrows + GT arrows on all images.
All output saved to results/pose/orientation_viz_pose/ (SEPARATE from hybrid pipeline).
"""
import os,sys,math
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANNOTATIONS_CSV="annotations.csv"
PRED_CSV=os.path.join("results","pose","predictions_pose.csv")
IMAGES_DIR="images"
VIZ_DIR=os.path.join("results","pose","orientation_viz_pose")
WORST_PNG=os.path.join("results","pose","worst_orientations_pose.png")
DIST_THRESHOLD=25.0; IOU_THRESHOLD=0.30; ARROW_LEN=28

def _iou(p,g):
    px1,py1,px2,py2=p["pred_x1"],p["pred_y1"],p["pred_x2"],p["pred_y2"]
    gx1,gy1=g["bbox_x"],g["bbox_y"]; gx2,gy2=gx1+g["bbox_w"],gy1+g["bbox_h"]
    ix=max(0.,min(px2,gx2)-max(px1,gx1)); iy=max(0.,min(py2,gy2)-max(py1,gy1))
    inter=ix*iy
    if inter==0: return 0.
    union=(px2-px1)*(py2-py1)+g["bbox_w"]*g["bbox_h"]-inter
    return inter/union if union>0 else 0.

def _dist(p,g):
    import math; return math.sqrt((p["pred_cx"]-g["center_x"])**2+(p["pred_cy"]-g["center_y"])**2)

def _match(preds,gts):
    from scipy.optimize import linear_sum_assignment
    if not preds or not gts: return []
    cost=np.full((len(preds),len(gts)),1e9)
    for i,p in enumerate(preds):
        for j,g in enumerate(gts):
            d=_dist(p,g)
            if d<=DIST_THRESHOLD and _iou(p,g)>=IOU_THRESHOLD: cost[i,j]=d
    ri,ci=linear_sum_assignment(cost)
    return [(r,c) for r,c in zip(ri,ci) if cost[r,c]<1e8]

def err_color(e):
    if e is None: return (128,128,128)
    if e<=20: return (40,200,40)
    if e<=45: return (0,180,255)
    return (0,40,240)

def draw_arrow(img,cx,cy,ang,length,color,thickness=2):
    rad=math.radians(ang)
    ex,ey=int(cx+length*math.cos(rad)),int(cy+length*math.sin(rad))
    cv2.arrowedLine(img,(int(cx),int(cy)),(ex,ey),color,thickness,tipLength=0.35,line_type=cv2.LINE_AA)

def circular_err(pred,gt):
    diff=abs(pred-gt)%360.; return min(diff,360.-diff)

def visualize_image(img_name,gt_rows,pred_rows,out_dir):
    img=cv2.imread(os.path.join(IMAGES_DIR,img_name))
    if img is None: return []
    pairs=_match(pred_rows,gt_rows); gallery=[]
    for pi,gi in pairs:
        p,g=pred_rows[pi],gt_rows[gi]
        pred_ang=float(p.get("pred_angle_deg",-1)); gt_ang=float(g["angle_deg"])
        ok=bool(p.get("has_keypoints",False)) and pred_ang>=0
        err=circular_err(pred_ang,gt_ang) if ok else None
        cx,cy=int(p["pred_cx"]),int(p["pred_cy"])
        color=err_color(err)
        cv2.rectangle(img,(int(p["pred_x1"]),int(p["pred_y1"])),(int(p["pred_x2"]),int(p["pred_y2"])),color,2)
        if ok:
            draw_arrow(img,cx,cy,pred_ang,ARROW_LEN,color,2)
            draw_arrow(img,cx,cy,gt_ang,int(ARROW_LEN*0.75),(0,165,255),1)
            # Draw keypoints
            cv2.circle(img,(int(p["kp1_x"]),int(p["kp1_y"])),4,(255,0,0),-1)  # joint=blue
            cv2.circle(img,(int(p["kp2_x"]),int(p["kp2_y"])),4,(0,0,255),-1)  # tab=red
        err_str=f"{err:.0f}deg" if err is not None else "no-kp"
        cv2.putText(img,f"p:{pred_ang:.0f} g:{gt_ang:.0f} e:{err_str}",
                    (int(p["pred_x1"]),max(10,int(p["pred_y1"])-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.36,color,1,cv2.LINE_AA)
        pad=4
        x1c=max(0,int(p["pred_x1"])-pad); y1c=max(0,int(p["pred_y1"])-pad)
        x2c=min(img.shape[1],int(p["pred_x2"])+pad); y2c=min(img.shape[0],int(p["pred_y2"])+pad)
        patch=cv2.resize(img[y1c:y2c,x1c:x2c],(80,80)) if y2c>y1c and x2c>x1c else None
        gallery.append((err if err is not None else 999,patch,img_name,pred_ang,gt_ang))
    cv2.putText(img,"POSE: GREEN<=20 AMBER<=45 RED>45 BLUE=joint RED-dot=tab",
                (6,img.shape[0]-8),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,255),1,cv2.LINE_AA)
    os.makedirs(out_dir,exist_ok=True)
    cv2.imwrite(os.path.join(out_dir,img_name),img)
    return gallery

def save_gallery(items,out_path,n=12):
    worst=sorted([i for i in items if i[0]<999],key=lambda x:-x[0])[:n]
    if not worst: return
    cols=4; rows=math.ceil(len(worst)/cols)
    fig,axes=plt.subplots(rows,cols,figsize=(cols*2.5,rows*2.8))
    fig.suptitle("Pose Model -- Worst Orientation Predictions",fontsize=12,fontweight="bold")
    axes=np.array(axes).flatten()
    for ax in axes: ax.axis("off")
    for idx,(err,patch,img_name,pred_ang,gt_ang) in enumerate(worst):
        ax=axes[idx]
        if patch is not None: ax.imshow(cv2.cvtColor(patch,cv2.COLOR_BGR2RGB))
        ax.set_title(f"err={err:.0f}deg\np={pred_ang:.0f} g={gt_ang:.0f}",fontsize=8)
        ax.axis("off")
    plt.tight_layout(); plt.savefig(out_path,dpi=120); plt.close()
    print(f"  [saved] {out_path}")

def main():
    print("="*60); print("  POSE STEP 5: Visualize Pose Results"); print("="*60)
    for path,name in [(ANNOTATIONS_CSV,"annotations.csv"),(PRED_CSV,"predictions_pose.csv")]:
        if not os.path.exists(path): print(f"[ERROR] {name} not found."); sys.exit(1)
    gt_df=pd.read_csv(ANNOTATIONS_CSV); pred_df=pd.read_csv(PRED_CSV)
    images=sorted(gt_df["image"].unique())
    print(f"[OK] GT:{len(gt_df)} | Preds:{len(pred_df)} | Images:{len(images)}")
    print(f"  Output -> {VIZ_DIR}/\n")
    all_gallery=[]
    for idx,img_name in enumerate(images):
        gt_rows=gt_df[gt_df["image"]==img_name].to_dict("records")
        pred_rows=pred_df[pred_df["image"]==img_name].to_dict("records")
        items=visualize_image(img_name,gt_rows,pred_rows,VIZ_DIR)
        all_gallery.extend(items)
        print(f"  [{idx+1:>3}] {img_name}  ({len(gt_rows)} GT, {len(pred_rows)} pred)")
    print(f"\n  Saving failure gallery ...")
    save_gallery(all_gallery,WORST_PNG)
    print(f"\n{'='*60}\n  [DONE] Pose visualisations saved to {VIZ_DIR}/\n{'='*60}\n")

if __name__=="__main__": main()
