"""Compute full P/R/F1 for all three models on test set."""
import pandas as pd, numpy as np, json, os

gt_df    = pd.read_csv('annotations.csv')
det_csv  = pd.read_csv('results/predictions.csv')
hyb_csv  = pd.read_csv('results/per_tube_orientation.csv')
pos_csv  = pd.read_csv('results/pose/per_tube_orientation_pose.csv')
det_m    = json.load(open('results/metrics.json'))
pose_preds = pd.read_csv('results/pose/predictions_pose.csv')

test_labels = 'yolo_dataset/labels/test'
test_imgs   = sorted(f.replace('.txt','.png') for f in os.listdir(test_labels) if f.endswith('.txt'))
n_gt_test   = len(gt_df[gt_df['image'].isin(test_imgs)])

THRESHOLDS = [10, 20, 30, 45]
SEP = '=' * 62

# ── MODEL 1: Detection ────────────────────────────────────────────────
dm = det_m['test_set']
print(SEP)
print('  MODEL 1: YOLOv8n DETECTION  (test set)')
print(SEP)
print('  GT tubes       :', n_gt_test)
print('  TP             :', dm['true_positives'])
print('  FP             :', dm['false_positives'])
print('  FN             :', dm['false_negatives'])
print('  Precision      : %.4f' % dm['precision'])
print('  Recall         : %.4f' % dm['recall'])
print('  F1             : %.4f' % dm['f1_score'])
print('  IoU  (avg TP)  : %.4f' % dm['avg_iou_tp'])
print('  Position MAE   : %.2f px' % dm['position_mae_px'])

# ── Orientation metrics helper ────────────────────────────────────────
def orient_metrics(df_test, n_gt, n_pred, label):
    errors = df_test['angle_err'].dropna().values.astype(float)
    mae    = float(np.mean(errors))   if len(errors) else None
    med    = float(np.median(errors)) if len(errors) else None
    print()
    print(SEP)
    print('  ' + label)
    print(SEP)
    print('  GT tubes       :', n_gt)
    print('  Matched pairs  :', len(df_test))
    print('  Valid angle err:', len(errors))
    if mae is not None:
        print('  Mean Angle Err : %.2f deg' % mae)
        print('  Median Err     : %.2f deg' % med)
    print()
    hdr = '  %10s  %5s  %5s  %5s  %10s  %8s  %8s' % (
        'Threshold','TP','FP','FN','Precision','Recall','F1')
    print(hdr)
    print('  ' + '-'*62)
    for thr in THRESHOLDS:
        tp = int(np.sum(errors <= thr))
        fp = n_pred - tp
        fn = n_gt   - tp
        p  = tp / n_pred if n_pred > 0 else 0.0
        r  = tp / n_gt   if n_gt   > 0 else 0.0
        f1 = 2*p*r/(p+r) if (p+r)  > 0 else 0.0
        print('  within %3d deg  %5d  %5d  %5d  %10.4f  %8.4f  %8.4f' % (
            thr, tp, fp, fn, p, r, f1))

# ── MODEL 2: Hybrid ───────────────────────────────────────────────────
hyb_test = hyb_csv[hyb_csv['image'].isin(test_imgs)].copy()
n_hyb_pred = len(det_csv[det_csv['image'].isin(test_imgs)])
orient_metrics(hyb_test, n_gt_test, n_hyb_pred, 'MODEL 2: Hybrid PCA + ResNet18 Flip Classifier')

# ── MODEL 3: Pose ─────────────────────────────────────────────────────
pos_test   = pos_csv[pos_csv['image'].isin(test_imgs)].copy()
n_pose_pred = len(pose_preds[pose_preds['image'].isin(test_imgs)])
orient_metrics(pos_test, n_gt_test, n_pose_pred, 'MODEL 3: YOLOv8n-Pose')

print()
print(SEP)
print('  METRIC DEFINITIONS')
print('  TP = matched pair with angle_err <= threshold')
print('  FP = predictions outside threshold (wrong angle or no GT match)')
print('  FN = GT tubes not correctly predicted within threshold')
print('  Precision = TP / (TP+FP) = TP / n_predictions')
print('  Recall    = TP / (TP+FN) = TP / n_GT_tubes')
print(SEP)
