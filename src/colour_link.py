"""Colour-layer linking: split the mask by ink colour, then link each colour layer on its own.

Why: with perfect grouping the host model's own mask scores 0.91 (val40) / 0.85 (hold40) against 0.68 / 0.59 for
tour linking (src/eval_maskoracle.py), so the loss is in grouping touching curves. Touching annotated curves mostly
differ in colour (val40: median Lab distance 117, only 13 % of touching pairs closer than 40; work/colour_sep.py).
Within one colour layer curves rarely touch, so tour linking there is close to one component = one curve.

colour_curves(mask, rgb, k=8, merge_de=30, min_layer_frac=0.002, **tour_kw) -> curves (competition format)
"""
import cv2
import numpy as np
from skimage.color import rgb2lab

import link

SAMPLE = 200_000


def palette(lab, k=8, merge_de=30.0, seed=0):
    """k-means centres in Lab, then centres closer than merge_de are merged (greedy, largest first)"""
    rng = np.random.default_rng(seed)
    s = lab[rng.choice(len(lab), min(SAMPLE, len(lab)), replace=False)].astype(np.float32)
    k = max(1, min(k, len(s)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(seed)
    _, lbl, C = cv2.kmeans(s, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    n = np.bincount(lbl.ravel(), minlength=k)
    keep = []
    for i in np.argsort(-n):
        if all(np.linalg.norm(C[i] - C[j]) >= merge_de for j in keep):
            keep.append(i)
    return C[keep]


def colour_curves(mask, rgb, k=8, merge_de=30.0, min_layer_frac=0.002, max_curves=300, **kw):
    mask = np.asarray(mask, bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    lab = rgb2lab(rgb[ys, xs][None].astype(np.float32) / 255.0)[0]
    C = palette(lab, k, merge_de)
    d = ((lab[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    lbl = d.argmin(1)
    curves = []
    for c in range(len(C)):
        sel = lbl == c
        if sel.sum() < min_layer_frac * len(lbl):
            continue
        layer = np.zeros_like(mask)
        layer[ys[sel], xs[sel]] = True
        curves += link.mask_to_curves(layer, None, **kw)
    curves.sort(key=lambda c: -len(c))
    return curves[:max_curves]
