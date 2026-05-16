"""
src/orient_pipeline.py  --  CORE ORIENTATION ENGINE (Hybrid PCA + CNN)
======================================================================
Pipeline:
    1. Padded crop extraction
    2. Grayscale + multi-strategy Canny edge detection
    3. Morphological closing
    4. Largest-contour selection
    5. PCA -> main orientation axis (0-180 deg, ambiguous)
    6a. [Hybrid mode]      CNN flip classifier resolves 180-deg ambiguity
    6b. [PCA-only mode]    Tab-protrusion heuristic (fallback)
    7. Confidence classification

Public API
----------
    load_flip_model(weights_path, device)          -> model or None
    predict_flip(model, crop_bgr, device)          -> 0 or 1
    estimate_orientation(image_bgr, bbox,
                         padding, flip_model,
                         device)                   -> dict
    batch_estimate(image_bgr, bboxes, ...)         -> list[dict]

No main() -- imported by infer_orientation.py and visualize_orientation.py.
"""

import cv2
import numpy as np
import math

# -- Constants -----------------------------------------------------------------
MIN_CONTOUR_AREA = 80     # px sq -- smaller contours are noise
HIGH_CONF_AREA   = 400    # px sq -- confidence thresholds
MED_CONF_AREA    = 150
BLUR_KSIZE       = (5, 5)
BLUR_SIGMA       = 1.4
MORPH_KSIZE      = (3, 3)
MORPH_ITERS      = 1
DEFAULT_PADDING  = 20     # pixels added around the YOLO bbox
CNN_INPUT_SIZE   = 64     # must match training


# -- Internal helpers ----------------------------------------------------------

def _padded_crop(image, bbox, padding, img_h, img_w):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1p = max(0, x1 - padding)
    y1p = max(0, y1 - padding)
    x2p = min(img_w - 1, x2 + padding)
    y2p = min(img_h - 1, y2 + padding)
    return image[y1p:y2p, x1p:x2p], x1p, y1p


def _canny_thresh(gray, low, high):
    return cv2.Canny(gray, low, high)


def _preprocess_strategies(crop_bgr):
    """
    Try four preprocessing strategies in order.
    Returns the first edge map that yields a usable contour.
    """
    gray   = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, BLUR_KSIZE, BLUR_SIGMA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KSIZE)

    def close_and_check(edges):
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel,
                                  iterations=MORPH_ITERS)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        ok = any(cv2.contourArea(c) >= MIN_CONTOUR_AREA for c in cnts)
        return closed, ok

    # Strategy 1 -- Otsu adaptive
    otsu, _ = cv2.threshold(blur, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    e1, ok = close_and_check(_canny_thresh(blur, max(10.0, 0.4*otsu),
                                            min(255.0, 1.2*otsu)))
    if ok:
        return e1

    # Strategy 2 -- fixed moderate
    e2, ok = close_and_check(_canny_thresh(blur, 30, 100))
    if ok:
        return e2

    # Strategy 3 -- aggressive low thresholds
    e3, ok = close_and_check(_canny_thresh(blur, 10, 50))
    if ok:
        return e3

    # Strategy 4 -- morphological gradient
    dilated = cv2.dilate(blur, kernel, iterations=2)
    eroded  = cv2.erode(blur, kernel, iterations=2)
    grad    = cv2.subtract(dilated, eroded)
    _, grad_bin = cv2.threshold(grad, 20, 255, cv2.THRESH_BINARY)
    e4, ok  = close_and_check(grad_bin)
    if ok:
        return e4

    return e3   # best available fallback


def _select_contour(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        if cv2.contourArea(cnt) >= MIN_CONTOUR_AREA:
            return cnt
    return None


def _pca_on_contour(cnt):
    pts = cnt.reshape(-1, 2).astype(np.float64)
    mean, evecs, evals = cv2.PCACompute2(pts, mean=np.array([]))
    return mean[0], evecs[0], evecs[1], evals[0, 0], evals[1, 0]


def _project_and_resolve(cnt, centroid, evec0):
    pts  = cnt.reshape(-1, 2).astype(np.float64)
    proj = (pts - centroid) @ evec0
    tab_pt   = tuple(pts[np.argmax(proj)].astype(int))
    hinge_pt = tuple(pts[np.argmin(proj)].astype(int))
    return tab_pt, hinge_pt


def _confidence(area):
    if area >= HIGH_CONF_AREA:
        return "high"
    if area >= MED_CONF_AREA:
        return "medium"
    return "low"


def _fail_result(status):
    return {
        "angle_deg":    -1.0,
        "pca_angle":    -1.0,
        "flip":         -1,
        "mode":         "failed",
        "tab_point":    (-1, -1),
        "hinge_point":  (-1, -1),
        "contour_area": 0.0,
        "confidence":   "low",
        "status":       status,
    }


# -- Flip-model API (Hybrid PCA + CNN) -----------------------------------------

def load_flip_model(weights_path, device="cpu"):
    """
    Load the trained binary flip classifier (ResNet18).
    Returns the model in eval mode, or None if file not found.
    """
    import os
    if not weights_path or not os.path.exists(weights_path):
        return None
    try:
        import torch
        import torchvision.models as models
        import torch.nn as nn

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        ckpt  = torch.load(weights_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()
        return model
    except Exception as e:
        print(f"[WARN] Could not load flip model: {e}")
        return None


def predict_flip(model, crop_bgr, device="cpu"):
    """
    Returns 0 (keep pca_angle) or 1 (add 180 deg).
    """
    import torch
    import torchvision.transforms as T

    resized = cv2.resize(crop_bgr, (CNN_INPUT_SIZE, CNN_INPUT_SIZE))
    rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    tf = T.Compose([
        T.ToPILImage(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
    x = tf(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()

    return 1 if prob > 0.5 else 0


# -- Public API ----------------------------------------------------------------

def estimate_orientation(image_bgr, bbox, padding=DEFAULT_PADDING,
                         flip_model=None, device="cpu"):
    """
    Estimate the 0-360 deg lid orientation for a single tube.

    Parameters
    ----------
    image_bgr  : np.ndarray  Full image (HxWx3, BGR).
    bbox       : sequence    (x1, y1, x2, y2) in pixel coordinates.
    padding    : int         Extra pixels around bbox before cropping.
    flip_model : model       Loaded ResNet18 flip classifier (or None).
                             When provided, CNN resolves 180-deg ambiguity.
                             When None, falls back to tab-protrusion heuristic.
    device     : str         'cpu' or 'cuda'

    Returns
    -------
    dict:
        angle_deg    float  Predicted orientation 0-360 deg. -1 if failed.
        pca_angle    float  Raw PCA axis angle 0-180 deg. -1 if failed.
        flip         int    0 or 1 (CNN decision). -1 if failed.
        mode         str    'hybrid' | 'pca_heuristic' | 'failed'
        tab_point    tuple  (x, y) in full-image coords.
        hinge_point  tuple  (x, y) in full-image coords.
        contour_area float  Largest contour area px sq.
        confidence   str    'high' | 'medium' | 'low'
        status       str    'ok' | 'no_contour' | 'tiny_contour' | 'empty_crop'
    """
    img_h, img_w = image_bgr.shape[:2]
    crop, off_x, off_y = _padded_crop(image_bgr, bbox, padding, img_h, img_w)

    if crop.size == 0:
        return _fail_result("empty_crop")

    edges = _preprocess_strategies(crop)
    cnt   = _select_contour(edges)
    if cnt is None:
        return _fail_result("no_contour")

    area = cv2.contourArea(cnt)
    if area < MIN_CONTOUR_AREA:
        return _fail_result("tiny_contour")

    # PCA -- orientation axis
    centroid_crop, evec0, _, _, _ = _pca_on_contour(cnt)
    pca_angle_deg = math.degrees(
        math.atan2(float(evec0[1]), float(evec0[0]))
    ) % 180.0

    # Tab/hinge -- for coordinate reporting
    tab_crop, hinge_crop = _project_and_resolve(cnt, centroid_crop, evec0)
    tab_full   = (tab_crop[0]   + off_x, tab_crop[1]   + off_y)
    hinge_full = (hinge_crop[0] + off_x, hinge_crop[1] + off_y)

    # 180-deg disambiguation
    if flip_model is not None:
        # HYBRID: CNN decides which PCA pole is the tab
        flip      = predict_flip(flip_model, crop, device)
        angle_deg = (pca_angle_deg + 180.0 * flip) % 360.0
        mode      = "hybrid"
    else:
        # FALLBACK: tab-protrusion heuristic
        dx = tab_crop[0] - hinge_crop[0]
        dy = tab_crop[1] - hinge_crop[1]
        angle_deg = math.degrees(math.atan2(dy, dx)) % 360.0
        flip      = 0
        mode      = "pca_heuristic"

    return {
        "angle_deg":    round(angle_deg, 2),
        "pca_angle":    round(pca_angle_deg, 2),
        "flip":         flip,
        "mode":         mode,
        "tab_point":    tab_full,
        "hinge_point":  hinge_full,
        "contour_area": round(area, 1),
        "confidence":   _confidence(area),
        "status":       "ok",
    }


def batch_estimate(image_bgr, bboxes, padding=DEFAULT_PADDING,
                   flip_model=None, device="cpu"):
    """Convenience wrapper for multiple bboxes."""
    return [estimate_orientation(image_bgr, bb, padding, flip_model, device)
            for bb in bboxes]
