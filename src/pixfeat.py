"""CPU segmentation: per-pixel features + LightGBM, evaluated only on 'ink' pixels (not paper-white).

features(rgb) -> (cand, X): cand = bool (H, W) candidate mask, X = float32 (n_cand, F) features of those pixels.
"""
import cv2
import numpy as np

FEATURES = ["R", "G", "B", "L", "A", "Bb", "S", "Hc", "Hs",
            "L_bg", "L_rel", "L_min5", "L_mean5", "S_mean5", "ink_mean9",
            "hrun41", "vrun41", "hrun151", "vrun151", "x_rel"]


def ink_mask(lab, hsv, l_thr=215, s_thr=50):
    return (lab[..., 0] < l_thr) | (hsv[..., 1] > s_thr)


def features(rgb, rows=None):
    """rgb: uint8 (H, W, 3). Returns (cand, X)."""
    H, W = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)                 # 8-bit: L 0..255, a/b offset 128
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)                 # H 0..179
    L = lab[..., 0]
    ink = ink_mask(lab, hsv)
    cand = ink
    ink8 = ink.astype(np.uint8)
    # grid / straight lines: ink that survives an opening with a long horizontal or vertical kernel
    h41 = cv2.morphologyEx(ink8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 1)))
    v41 = cv2.morphologyEx(ink8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 41)))
    h151 = cv2.morphologyEx(ink8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (151, 1)))
    v151 = cv2.morphologyEx(ink8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 151)))
    L_bg = cv2.dilate(L, np.ones((15, 15), np.uint8))           # local paper brightness
    L_min5 = cv2.erode(L, np.ones((5, 5), np.uint8))
    L_mean5 = cv2.blur(L, (5, 5))
    S_mean5 = cv2.blur(hsv[..., 1], (5, 5))
    ink_mean9 = cv2.blur(ink8 * 255, (9, 9))
    hue = hsv[..., 0].astype(np.float32) * (2 * np.pi / 180)
    idx = np.nonzero(cand)
    x_rel = (idx[1] / max(1, W - 1)).astype(np.float32)
    cols = [rgb[..., 0][idx], rgb[..., 1][idx], rgb[..., 2][idx], L[idx], lab[..., 1][idx], lab[..., 2][idx],
            hsv[..., 1][idx], np.cos(hue[idx]), np.sin(hue[idx]),
            L_bg[idx], L_bg[idx].astype(np.int16) - L[idx], L_min5[idx], L_mean5[idx], S_mean5[idx], ink_mean9[idx],
            h41[idx], v41[idx], h151[idx], v151[idx], x_rel]
    X = np.stack([np.asarray(c, np.float32) for c in cols], 1)
    return cand, X


def zone_mask(shape, zone):
    H, W = shape
    v = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in zone:
        v[max(0, int(y0)):int(np.ceil(y1)) + 1, max(0, int(x0)):int(np.ceil(x1)) + 1] = True
    return v


def predict_mask(model, rgb, thr=0.5, block=8000):
    """Probability > thr on candidate pixels, processed in row blocks (bounded memory)."""
    H, W = rgb.shape[:2]
    out = np.zeros((H, W), bool)
    pad = 80                                                    # context for the long morphological kernels
    for y0 in range(0, H, block):
        a, b = max(0, y0 - pad), min(H, y0 + block + pad)
        cand, X = features(np.ascontiguousarray(rgb[a:b]))
        if len(X):
            p = model.predict(X, num_threads=0) if hasattr(model, "predict") else model(X)
            m = np.zeros(cand.shape, bool)
            m[cand] = p > thr
            out[y0:min(H, y0 + block)] = m[y0 - a:y0 - a + min(block, H - y0)]
    return out


def predict_prob(model, rgb, block=8000):
    """Like predict_mask but returns the probability map as uint8 (0..255; 0 off the candidate pixels), so that
    several thresholds can be tried from one pass."""
    H, W = rgb.shape[:2]
    out = np.zeros((H, W), np.uint8)
    pad = 80
    for y0 in range(0, H, block):
        a, b = max(0, y0 - pad), min(H, y0 + block + pad)
        cand, X = features(np.ascontiguousarray(rgb[a:b]))
        if len(X):
            p = model.predict(X, num_threads=0) if hasattr(model, "predict") else model(X)
            m = np.zeros(cand.shape, np.uint8)
            m[cand] = np.clip(np.round(p * 255), 1, 255).astype(np.uint8)
            out[y0:min(H, y0 + block)] = m[y0 - a:y0 - a + min(block, H - y0)]
    return out
