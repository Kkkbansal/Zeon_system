"""
src/inference.py  --  STEP 3
Run the trained YOLOv8n model on ALL 70 images.
Saves results/predictions.csv and results/visualizations/
Run from project root: python src/inference.py
"""

import os
import sys
import cv2
import pandas as pd

IMAGES_DIR  = "images"
OUTPUT_CSV  = os.path.join("results", "predictions.csv")
VIZ_DIR     = os.path.join("results", "visualizations")
CONF_THRESH = 0.40    # raised from 0.25 -- cuts FPs while keeping recall high
MAX_VIZ     = 20

_WEIGHT_CANDIDATES = [
    os.path.join("runs", "detect", "tube_det",  "weights", "best.pt"),
    os.path.join("runs", "detect", "tube_det2", "weights", "best.pt"),
    os.path.join("runs", "detect", "runs", "detect", "tube_det",  "weights", "best.pt"),
    os.path.join("runs", "detect", "runs", "detect", "tube_det2", "weights", "best.pt"),
]


def find_weights():
    for p in _WEIGHT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def draw_predictions(img_path, detections, out_path):
    img = cv2.imread(img_path)
    if img is None:
        return
    for det in detections:
        x1, y1 = int(det["pred_x1"]), int(det["pred_y1"])
        x2, y2 = int(det["pred_x2"]), int(det["pred_y2"])
        cx, cy  = int(det["pred_cx"]),  int(det["pred_cy"])
        conf    = det["confidence"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (220, 80, 0), 2)
        cv2.drawMarker(img, (cx, cy), (220, 80, 0), cv2.MARKER_CROSS, 12, 2)
        cv2.putText(img, f"tube {conf:.2f}", (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 80, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"Detections: {len(detections)}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img)


def main():
    print("=" * 60)
    print("  STEP 3: Running Inference  (inference.py)")
    print("=" * 60)

    weights = find_weights()
    if weights is None:
        print("[ERROR] No trained model found. Run src/train.py first.")
        sys.exit(1)
    print(f"[OK] Model : {weights}")

    if not os.path.isdir(IMAGES_DIR):
        print(f"[ERROR] {IMAGES_DIR}/ not found. Run from project root.")
        sys.exit(1)

    image_files = sorted(f for f in os.listdir(IMAGES_DIR) if f.endswith(".png"))
    print(f"[OK] Found {len(image_files)} images")

    from ultralytics import YOLO
    model = YOLO(weights)

    os.makedirs("results", exist_ok=True)
    os.makedirs(VIZ_DIR,  exist_ok=True)

    all_preds = []
    print(f"\n  {'#':>4}  {'Image':<40}  {'Det':>5}  Conf")
    print(f"  {'-' * 60}")

    for idx, img_name in enumerate(image_files):
        img_path = os.path.join(IMAGES_DIR, img_name)
        res = model.predict(source=img_path, conf=CONF_THRESH,
                            verbose=False, save=False)
        img_preds = []
        if res[0].boxes is not None:
            for i in range(len(res[0].boxes)):
                xyxy = res[0].boxes.xyxy[i].cpu().numpy()
                conf = float(res[0].boxes.conf[i].cpu().numpy())
                x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), \
                                  float(xyxy[2]), float(xyxy[3])
                img_preds.append({
                    "image":       img_name,
                    "pred_cx":     round((x1+x2)/2, 2),
                    "pred_cy":     round((y1+y2)/2, 2),
                    "pred_x1":    round(x1, 2),
                    "pred_y1":    round(y1, 2),
                    "pred_x2":    round(x2, 2),
                    "pred_y2":    round(y2, 2),
                    "confidence":  round(conf, 4),
                })
        all_preds.extend(img_preds)
        confs    = [d["confidence"] for d in img_preds]
        conf_str = f"{min(confs):.2f}-{max(confs):.2f}" if confs else "--"
        print(f"  [{idx+1:>3}]  {img_name:<40}  {len(img_preds):>5}  {conf_str}")

        if idx < MAX_VIZ:
            draw_predictions(img_path, img_preds, os.path.join(VIZ_DIR, img_name))

    pd.DataFrame(all_preds).to_csv(OUTPUT_CSV, index=False)
    print(f"\n{'=' * 60}")
    print(f"  [DONE] {len(all_preds)} detections saved to {OUTPUT_CSV}")
    print(f"  Next step -> python src/evaluate.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
