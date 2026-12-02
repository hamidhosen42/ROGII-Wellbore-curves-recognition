"""Features of one predicted curve, for a learned keep/drop filter (shared by training and inference).

feats(curves, prob, rgb) -> (n_curves, n_feats) float array, FEATS = column names.
"""
import numpy as np
from skimage.color import rgb2lab

FEATS = ["rows", "npts", "row_cover", "x_min", "x_max", "x_range", "x_std", "x_rel", "jag", "lin_resid",
         "p_mean", "p10", "p50", "L", "a", "b", "chroma", "dup10", "dup_len_ratio", "n_curves", "rank_len",
         "W", "H", "frac_rows_well", "dup5", "dup_de"]


def _profile(cv):
    P = np.array([q for q in cv if q is not None], float)
    r, i = np.unique(P[:, 1].astype(np.int64), return_index=True)
    return P, r, P[i, 0]


def feats(curves, prob, rgb):
    H, W = prob.shape
    prof = [_profile(c) for c in curves]
    inks = []
    for P, r, x in prof:
        xi = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1); yi = np.clip(P[:, 1].astype(int), 0, H - 1)
        inks.append(rgb2lab(np.median(rgb[yi, xi], 0)[None, None].astype(np.float32) / 255.0)[0, 0])
    lens = np.array([len(p[1]) for p in prof], float)
    order = np.argsort(-lens); rank = np.empty(len(curves)); rank[order] = np.arange(len(curves))
    out = []
    for k, (P, r, x) in enumerate(prof):
        xi = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1); yi = np.clip(P[:, 1].astype(int), 0, H - 1)
        pv = prob[yi, xi] / 255.0
        ink = rgb[yi, xi]
        lab = rgb2lab(np.median(ink, 0)[None, None].astype(np.float32) / 255.0)[0, 0]
        rows = r[-1] - r[0] + 1
        dx = np.abs(np.diff(x)) if len(x) > 1 else np.zeros(1)
        if len(r) > 2:
            A = np.vstack([r, np.ones_like(r)]).T.astype(float)
            coef, *_ = np.linalg.lstsq(A, x, rcond=None); resid = float(np.std(x - A @ coef))
        else:
            resid = 0.0
        # how much of this curve runs next to a longer curve (a duplicate read of the same ink)
        best_share, best_ratio, best5, best_de = 0.0, 0.0, 0.0, 200.0
        for j, (_, rj, xj) in enumerate(prof):
            if j == k or lens[j] < lens[k] or rj[-1] < r[0] or rj[0] > r[-1]:
                continue
            com, ia, ib = np.intersect1d(r, rj, assume_unique=True, return_indices=True)
            if len(com):
                d = np.abs(x[ia] - xj[ib])
                s = (d <= 10).sum() / len(r)
                if s > best_share:
                    best_share, best_ratio = s, lens[k] / lens[j]
                    best_de = float(np.linalg.norm(inks[k] - inks[j]))
                best5 = max(best5, (d <= 5).sum() / len(r))
        out.append([rows, len(P), len(r) / rows, x.min(), x.max(), x.max() - x.min(), x.std(), x.mean() / W,
                    dx.mean(), resid, pv.mean(), np.percentile(pv, 10), np.median(pv), lab[0], lab[1], lab[2],
                    float(np.hypot(lab[1], lab[2])), best_share, best_ratio, len(curves), rank[k], W, H, rows / H, best5, best_de])
    return np.asarray(out, float).reshape(-1, len(FEATS))
