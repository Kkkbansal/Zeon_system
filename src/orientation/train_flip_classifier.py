"""
src/train_flip_classifier.py  --  STEP A (Flip Classifier Training)
====================================================================
Trains a ResNet18 binary classifier to resolve the 180-degree PCA
ambiguity:

    flip=0  →  keep θ_pca as final orientation
    flip=1  →  final orientation = (θ_pca + 180°) % 360

The model learns visual appearance cues (brightness asymmetry,
shape asymmetry, texture) to decide which end of the PCA axis is
the "tab" end of the microcentrifuge tube lid.

Inputs
------
    annotations.csv
    results/predictions_with_angles.csv   (contains pca_angle per tube)
    images/

Outputs
-------
    runs/flip_classifier/best.pt          model weights
    results/flip_classifier_training.png  loss + accuracy curves

Run from project root:
    python src/train_flip_classifier.py
"""

import os, sys, math, json, random
import cv2
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader

ANNOTATIONS_CSV  = "annotations.csv"
PRED_ANGLES_CSV  = os.path.join("results", "predictions_with_angles.csv")
IMAGES_DIR       = "images"
VAL_LABELS_DIR   = os.path.join("yolo_dataset", "labels", "val")
TEST_LABELS_DIR  = os.path.join("yolo_dataset", "labels", "test")
WEIGHTS_DIR      = os.path.join("runs", "flip_classifier")
BEST_PT          = os.path.join(WEIGHTS_DIR, "best.pt")
CURVE_PNG        = os.path.join("results", "flip_classifier_training.png")

CROP_SIZE        = 64      # pixels
CROP_PADDING     = 20      # pixels around YOLO bbox
BATCH_SIZE       = 16
EPOCHS_FROZEN    = 15      # freeze backbone, train head only
EPOCHS_FINETUNE  = 45      # unfreeze, fine-tune entire net
LR_HEAD          = 3e-4
LR_FINETUNE      = 8e-5
RANDOM_SEED      = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


# ── Helpers ───────────────────────────────────────────────────────────────────

def circular_error(a, b):
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def flip_label(pca_angle, gt_angle):
    """
    0 → keep pca_angle as final orientation
    1 → use (pca_angle + 180) % 360 as final orientation
    """
    err0 = circular_error(pca_angle,              gt_angle)
    err1 = circular_error((pca_angle + 180) % 360, gt_angle)
    return 1 if err1 < err0 else 0


def get_split_images(labels_dir):
    if not os.path.isdir(labels_dir):
        return []
    return sorted(f.replace(".txt", ".png")
                  for f in os.listdir(labels_dir) if f.endswith(".txt"))


def padded_crop(image, row, padding=CROP_PADDING):
    """Extract padded crop from image using prediction bbox."""
    h, w = image.shape[:2]
    x1 = max(0, int(row["pred_x1"]) - padding)
    y1 = max(0, int(row["pred_y1"]) - padding)
    x2 = min(w - 1, int(row["pred_x2"]) + padding)
    y2 = min(h - 1, int(row["pred_y2"]) + padding)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE))


def iou(p, g):
    px1,py1,px2,py2 = p["pred_x1"],p["pred_y1"],p["pred_x2"],p["pred_y2"]
    gx1,gy1 = g["bbox_x"],g["bbox_y"]
    gx2,gy2 = gx1+g["bbox_w"], gy1+g["bbox_h"]
    ix=max(0.0,min(px2,gx2)-max(px1,gx1)); iy=max(0.0,min(py2,gy2)-max(py1,gy1))
    inter=ix*iy
    if inter==0: return 0.0
    union=(px2-px1)*(py2-py1)+g["bbox_w"]*g["bbox_h"]-inter
    return inter/union if union>0 else 0.0


def dist(p, g):
    return math.sqrt((p["pred_cx"]-g["center_x"])**2+(p["pred_cy"]-g["center_y"])**2)


def match_preds_to_gt(preds, gts, dist_thresh=25.0, iou_thresh=0.30):
    """Simple greedy matching (sufficient for label generation)."""
    from scipy.optimize import linear_sum_assignment
    if not preds or not gts: return []
    cost = np.full((len(preds),len(gts)),1e9)
    for i,p in enumerate(preds):
        for j,g in enumerate(gts):
            d=dist(p,g)
            if d<=dist_thresh and iou(p,g)>=iou_thresh:
                cost[i,j]=d
    ri,ci = linear_sum_assignment(cost)
    return [(r,c) for r,c in zip(ri,ci) if cost[r,c]<1e8]


# ── Dataset ───────────────────────────────────────────────────────────────────

class FlipDataset(Dataset):
    def __init__(self, samples, augment=False):
        """
        samples: list of (crop_bgr, flip_label)  where crop_bgr is HxWx3 uint8
        """
        self.samples = samples
        self.augment = augment

        # Semantics-safe augmentations only (no spatial flips — they change which end is tab)
        aug_list = [
            T.ToPILImage(),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.4),
            T.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        plain_list = [
            T.ToPILImage(),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        self.tf_aug   = T.Compose(aug_list)
        self.tf_plain = T.Compose(plain_list)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        crop_bgr, label = self.samples[idx]
        # Convert BGR → RGB
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tf = self.tf_aug if self.augment else self.tf_plain
        x  = tf(crop_rgb)
        y  = torch.tensor([float(label)], dtype=torch.float32)
        return x, y


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(device):
    """ResNet18 pretrained; replace final FC with Binary output."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)   # binary: logit for flip=1
    return model.to(device)


def freeze_backbone(model):
    for name, param in model.named_parameters():
        param.requires_grad = (name.startswith("fc"))


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


# ── Data collection ───────────────────────────────────────────────────────────

def collect_samples(image_list, gt_df, pred_df):
    """
    For each image in image_list, match predictions to GT,
    extract padded crops, compute flip labels.
    Returns list of (crop_bgr, flip_label).
    """
    samples = []
    flip_counts = {0: 0, 1: 0}

    for img_name in image_list:
        img_path = os.path.join(IMAGES_DIR, img_name)
        if not os.path.exists(img_path):
            continue
        image  = cv2.imread(img_path)
        if image is None:
            continue

        g_rows = gt_df[gt_df["image"] == img_name].to_dict("records")
        p_rows = pred_df[pred_df["image"] == img_name].to_dict("records")
        pairs  = match_preds_to_gt(p_rows, g_rows)

        for pi, gi in pairs:
            p   = p_rows[pi]
            g   = g_rows[gi]
            pca = float(p.get("pca_angle", -1))
            if pca < 0:
                continue
            gt_ang  = float(g["angle_deg"])
            label   = flip_label(pca, gt_ang)
            crop    = padded_crop(image, p)
            if crop is None:
                continue
            samples.append((crop, label))
            flip_counts[label] += 1

    return samples, flip_counts


# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total_loss = 0.0
    correct = 0; total = 0

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds     = (torch.sigmoid(logits) > 0.5).float()
            correct  += (preds == y).sum().item()
            total    += len(y)

    return total_loss / max(total, 1), correct / max(total, 1)


# ── Save training curves ──────────────────────────────────────────────────────

def save_curves(history, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Flip Classifier Training", fontsize=13, fontweight="bold")

    ax1.plot(epochs, history["train_loss"], label="Train", color="#2196F3")
    ax1.plot(epochs, history["val_loss"],   label="Val",   color="#FF5722")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss")
    ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train", color="#2196F3")
    ax2.plot(epochs, history["val_acc"],   label="Val",   color="#FF5722")
    ax2.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, label="Random baseline")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"[OK] Training curves saved to {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  STEP A: Training Flip Classifier  (train_flip_classifier.py)")
    print("=" * 60)

    for path, name in [(ANNOTATIONS_CSV, "annotations.csv"),
                       (PRED_ANGLES_CSV, "predictions_with_angles.csv")]:
        if not os.path.exists(path):
            print(f"[ERROR] {name} not found. Run previous steps first.")
            sys.exit(1)

    gt_df   = pd.read_csv(ANNOTATIONS_CSV)
    pred_df = pd.read_csv(PRED_ANGLES_CSV)
    print(f"[OK] GT: {len(gt_df)} | Predictions: {len(pred_df)}")

    # ── Build splits ──────────────────────────────────────────────────
    val_imgs   = get_split_images(VAL_LABELS_DIR)
    test_imgs  = get_split_images(TEST_LABELS_DIR)
    all_imgs   = sorted(gt_df["image"].unique())
    val_set    = set(val_imgs); test_set = set(test_imgs)
    train_imgs = [i for i in all_imgs if i not in val_set and i not in test_set]
    print(f"[OK] Splits -> train:{len(train_imgs)} val:{len(val_imgs)} test:{len(test_imgs)}")

    # ── Collect samples ───────────────────────────────────────────────
    print("\n  Collecting training samples...")
    train_samples, tc = collect_samples(train_imgs, gt_df, pred_df)
    print(f"  Train: {len(train_samples)} samples  (flip=0:{tc[0]}  flip=1:{tc[1]})")

    print("  Collecting validation samples...")
    val_samples, vc = collect_samples(val_imgs, gt_df, pred_df)
    print(f"  Val:   {len(val_samples)} samples  (flip=0:{vc[0]}  flip=1:{vc[1]})")

    if len(train_samples) < 10:
        print("[ERROR] Too few training samples. Check pipeline.")
        sys.exit(1)

    # ── Data loaders ──────────────────────────────────────────────────
    train_ds = FlipDataset(train_samples, augment=True)
    val_ds   = FlipDataset(val_samples,   augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Device ────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[OK] Device: {device}")

    # ── Model ─────────────────────────────────────────────────────────
    model     = build_model(device)
    criterion = nn.BCEWithLogitsLoss()
    history   = {"train_loss":[],"val_loss":[],"train_acc":[],"val_acc":[]}
    best_val_acc = 0.0
    total_epochs = EPOCHS_FROZEN + EPOCHS_FINETUNE

    print(f"  Architecture : ResNet18 (pretrained)")
    print(f"  Epochs       : {EPOCHS_FROZEN} frozen + {EPOCHS_FINETUNE} fine-tune = {total_epochs} total")
    print(f"  Batch size   : {BATCH_SIZE}")
    print(f"  Train samples: {len(train_samples)}")
    print(f"  Val samples  : {len(val_samples)}")
    print()

    for epoch in range(1, total_epochs + 1):
        # Phase transition: unfreeze after frozen epochs
        if epoch == 1:
            freeze_backbone(model)
            optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=LR_HEAD)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS_FROZEN)
            print(f"  [Phase 1 — head only, backbone frozen]")

        if epoch == EPOCHS_FROZEN + 1:
            unfreeze_all(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR_FINETUNE)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS_FINETUNE)
            print(f"\n  [Phase 2 — full fine-tune, lr={LR_FINETUNE}]")

        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        marker = ""
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            os.makedirs(WEIGHTS_DIR, exist_ok=True)
            torch.save({"model_state": model.state_dict(),
                        "val_acc": best_val_acc,
                        "epoch": epoch}, BEST_PT)
            marker = "  <-- BEST"

        if epoch % 5 == 0 or epoch == 1 or epoch == total_epochs:
            print(f"  Epoch {epoch:>3}/{total_epochs}  "
                  f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.3f}  "
                  f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.3f}{marker}")

    print(f"\n{'=' * 60}")
    print(f"  [DONE] Best val accuracy : {best_val_acc:.3f}  ({best_val_acc*100:.1f}%)")
    print(f"  Saved to {BEST_PT}")
    print(f"{'=' * 60}")

    os.makedirs("results", exist_ok=True)
    save_curves(history, CURVE_PNG)

    # ── Save training metadata ────────────────────────────────────────
    meta = {
        "best_val_acc":  round(best_val_acc, 4),
        "train_samples": len(train_samples),
        "val_samples":   len(val_samples),
        "flip_train":    tc, "flip_val": vc,
        "epochs":        total_epochs,
        "device":        device,
    }
    with open(os.path.join(WEIGHTS_DIR, "training_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Next step -> python src/infer_orientation.py")
    print(f"  (flip classifier will be loaded automatically)\n")


if __name__ == "__main__":
    main()
