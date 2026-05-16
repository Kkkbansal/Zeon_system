"""
reorganize.py  --  One-time project restructuring script.

New structure:
  src/
    detection/        -- YOLO detector scripts
    orientation/      -- Hybrid PCA+CNN scripts
    pose/             -- YOLOv8-Pose scripts
    utils/            -- shared engine (orient_pipeline.py)

  results/
    detection/        -- detector outputs
    hybrid_orientation/  -- PCA+CNN outputs
    pose_orientation/    -- Pose model outputs
"""

import os, shutil

BASE = os.getcwd()

def mv(src, dst):
    src = os.path.join(BASE, src)
    dst = os.path.join(BASE, dst)
    if not os.path.exists(src):
        print(f'  [SKIP] {src} not found')
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        print(f'  [SKIP] dst exists: {dst}')
        return
    shutil.move(src, dst)
    print(f'  [MV] {src} -> {dst}')

def mkdirs(*paths):
    for p in paths:
        os.makedirs(os.path.join(BASE, p), exist_ok=True)

# ── Create new src sub-directories ────────────────────────────────────
mkdirs(
    'src/detection',
    'src/orientation',
    'src/pose',
    'src/utils',
    'results/detection',
    'results/hybrid_orientation',
    'results/pose_orientation',
)

# ── src/ renames ───────────────────────────────────────────────────────
# Detection scripts
mv('src/prepare_data.py',          'src/detection/prepare_dataset.py')
mv('src/train.py',                 'src/detection/train_detector.py')
mv('src/inference.py',             'src/detection/run_detector.py')
mv('src/evaluate.py',              'src/detection/evaluate_detector.py')
mv('src/analyze_orientations.py',  'src/detection/analyze_orientations.py')

# Hybrid orientation scripts
mv('src/orient_pipeline.py',       'src/utils/orient_pipeline.py')
mv('src/train_flip_classifier.py', 'src/orientation/train_flip_classifier.py')
mv('src/infer_orientation.py',     'src/orientation/run_orientation.py')
mv('src/evaluate_orientation.py',  'src/orientation/evaluate_orientation.py')
mv('src/visualize_orientation.py', 'src/orientation/visualize_orientation.py')

# Pose scripts
mv('src/prepare_pose_data.py',     'src/pose/prepare_pose_dataset.py')
mv('src/train_pose.py',            'src/pose/train_pose.py')
mv('src/infer_pose.py',            'src/pose/run_pose.py')
mv('src/evaluate_pose.py',         'src/pose/evaluate_pose.py')
mv('src/visualize_pose.py',        'src/pose/visualize_pose.py')

# Shared metrics
mv('src/compute_all_metrics.py',   'src/utils/compute_all_metrics.py')

# ── results/ reorganize ────────────────────────────────────────────────
# Detection results
mv('results/predictions.csv',             'results/detection/predictions.csv')
mv('results/metrics.json',                'results/detection/metrics.json')
mv('results/per_image_metrics.csv',       'results/detection/per_image_metrics.csv')
mv('results/visualizations',              'results/detection/visualizations')
mv('results/verify',                      'results/detection/verify')

# Hybrid orientation results
mv('results/predictions_with_angles.csv', 'results/hybrid_orientation/predictions_with_angles.csv')
mv('results/orientation_metrics.json',    'results/hybrid_orientation/metrics.json')
mv('results/per_tube_orientation.csv',    'results/hybrid_orientation/per_tube.csv')
mv('results/orientation_viz',             'results/hybrid_orientation/visualizations')
mv('results/orientation_eda',             'results/hybrid_orientation/eda')
mv('results/flip_classifier_training.png','results/hybrid_orientation/training_curves.png')
mv('results/worst_orientations.png',      'results/hybrid_orientation/worst_cases.png')
mv('results/convention_check.png',        'results/hybrid_orientation/convention_check.png')

# Pose orientation results
mv('results/pose/predictions_pose.csv',            'results/pose_orientation/predictions.csv')
mv('results/pose/orientation_metrics_pose.json',   'results/pose_orientation/metrics.json')
mv('results/pose/per_tube_orientation_pose.csv',   'results/pose_orientation/per_tube.csv')
mv('results/pose/orientation_viz_pose',            'results/pose_orientation/visualizations')
mv('results/pose/worst_orientations_pose.png',     'results/pose_orientation/worst_cases.png')

# Remove old empty pose dir
try:
    shutil.rmtree(os.path.join(BASE, 'results', 'pose'))
    print('  [RM] results/pose/ (empty)')
except: pass

print('\n[DONE] Restructuring complete.')
print('\nNew structure:')
for root, dirs, files in os.walk(BASE):
    dirs[:] = [d for d in sorted(dirs)
               if d not in ('__pycache__','.git','images','yolo_dataset',
                            'pose_dataset','runs','.ultralytics','node_modules')]
    level = root.replace(BASE,'').count(os.sep)
    indent = '    ' * level
    folder = os.path.basename(root)
    if level <= 3:
        print(f'{indent}{folder}/')
        for f in sorted(files):
            print(f'{indent}    {f}')
