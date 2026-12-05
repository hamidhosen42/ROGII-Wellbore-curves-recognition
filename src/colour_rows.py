"""Colour layers + row-wise extraction.

Every curve is a function of depth, and curves of the same ink colour are usually far apart (different tracks).
1. skeleton of the model's mask (centre pixels, so anti-aliased edges do not decide the colour);
2. palette of the well's skeleton colours (k-means in Lab, lightness down-weighted), every skeleton pixel -> layer;
3. in each layer, pixels are grouped with an anisotropic join (a few px across, many rows along the depth axis),
   small groups are dropped; one group = one curve;
4. a curve is read row by row: one point per row (the run centre), both ends for a wide run (a spike).

colour_row_curves(mask, rgb, **kw) -> curves in competition format.
"""
import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

DEFAULTS = dict(k=10, merge_de=25.0, l_weight=0.5, join_x=4, join_y=40, min_pix=300, min_rows=100, wide=6,
                part_gap=60, simplify=1.0, max_curves=300, grey_chroma=12.0, seed=0, merge_px=10.0, merge_share=0.5, merge_min_rows=30, multi_gap=20, multi_share=0.3, merge_col_de=1e9, merge_px_far=None)


def ridge(prob, thr=102):
    """row-wise ridge of a uint8 prob map: local x-maxima after a sigma-1 horizontal smoothing, prob >= thr.
    Keeps two touching curves apart where the skeleton of the merged mask has one line."""
    from scipy.ndimage import gaussian_filter1d
    ps = gaussian_filter1d(prob.astype(np.float32), 1.0, axis=1)
    l = np.pad(ps, ((0, 0), (1, 0)), mode='edge')[:, :-1]; r = np.pad(ps, ((0, 0), (0, 1)), mode='edge')[:, 1:]
    return (prob >= thr) & (ps > l) & (ps >= r)


def _palette(f, k, merge_de, seed):
    rng = np.random.default_rng(seed)
    s = f[rng.choice(len(f), min(200_000, len(f)), replace=False)].astype(np.float32)
    k = max(1, min(k, len(s)))
    cv2.setRNGSeed(seed)
    _, lbl, C = cv2.kmeans(s, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                           cv2.KMEANS_PP_CENTERS)
    n = np.bincount(lbl.ravel(), minlength=k)
    keep = []
    for i in np.argsort(-n):
        if all(np.linalg.norm(C[i] - C[j]) >= merge_de for j in keep):
            keep.append(i)
    return C[keep]


def _rows_to_curve(ys, x0, x1, p, used):
    """one curve through the runs of a group (sorted by row): in every row the cluster of runs (runs <= 3 px apart)
    nearest the last x is taken; other clusters are left for another curve (two curves of the same colour).
    A wide cluster is a spike: enter near the last x, leave at the far end. Marks the runs it takes in `used`."""
    pts, last = [], None
    i, n = 0, len(ys)
    while i < n:
        j = i
        while j < n and ys[j] == ys[i]:
            j += 1
        idx = [k for k in range(i, j) if not used[k]]
        if idx:
            cl, cur = [], [idx[0]]
            for k in idx[1:]:
                if x0[k] - x1[cur[-1]] <= 3:
                    cur.append(k)
                else:
                    cl.append(cur); cur = [k]
            cl.append(cur)
            if last is None:
                pick = cl[0]
            else:
                pick = min(cl, key=lambda c: max(0, x0[c[0]] - last, last - x1[c[-1]]))
            for k in pick:
                used[k] = True
            a, b = int(x0[pick[0]]), int(x1[pick[-1]])
            y = int(ys[i])
            if b - a + 1 <= p["wide"] or last is None:
                x = (a + b) / 2.0; pts.append((x, y)); last = x
            else:
                near, far = (a, b) if abs(a - last) <= abs(b - last) else (b, a)
                pts.append((float(near), y)); pts.append((float(far), y)); last = float(far)
        i = j
    return pts


def colour_row_curves(mask, rgb, **kw):
    extra = kw.pop('extra', None)                       # optional thin pixels OR-ed into the skeleton (e.g. prob ridge)
    p = dict(DEFAULTS, **kw)
    sk = skeletonize(np.asarray(mask, bool))
    if extra is not None:
        sk = sk | extra
    ys, xs = np.nonzero(sk)
    if len(ys) == 0:
        return []
    lab = rgb2lab(rgb[ys, xs][None].astype(np.float32) / 255.0)[0]
    f = lab * np.array([p["l_weight"], 1.0, 1.0], np.float32)
    C = _palette(f, p["k"], p["merge_de"], p["seed"])
    lbl = ((f[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * p["join_x"] + 1, 2 * p["join_y"] + 1))
    raw, rawcol = [], []
    for c in range(len(C)):
        sel = lbl == c
        if sel.sum() < p["min_pix"]:
            continue
        ly, lx = ys[sel], xs[sel]
        y0, x0_ = ly.min(), lx.min()
        layer = np.zeros((ly.max() - y0 + 1, lx.max() - x0_ + 1), np.uint8)
        layer[ly - y0, lx - x0_] = 1
        n, grp = cv2.connectedComponents(cv2.dilate(layer, kern), connectivity=8, ltype=cv2.CV_32S)
        g = grp[ly - y0, lx - x0_]
        order = np.lexsort((lx, ly, g))                  # pixels grouped, then row-major inside a group
        g, gy, gx = g[order], ly[order], lx[order]
        bounds = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            if b1 - b0 < p["min_pix"]:
                continue
            ry, rx = gy[b0:b1], gx[b0:b1]
            if ry[-1] - ry[0] < p["min_rows"]:
                continue
            brk = np.flatnonzero(np.r_[True, (ry[1:] != ry[:-1]) | (rx[1:] != rx[:-1] + 1)])
            rs = rx[brk]; re_ = rx[np.r_[brk[1:] - 1, len(rx) - 1]]; rrow = ry[brk]
            used = np.zeros(len(rrow), bool)
            # several curves of one colour in this group? rows holding two runs more than multi_gap px apart
            first = np.r_[True, rrow[1:] != rrow[:-1]]
            gaps = np.r_[0, rs[1:] - re_[:-1]]
            multi = np.unique(rrow[(~first) & (gaps > p["multi_gap"])])
            passes = 20 if len(multi) >= p["multi_share"] * len(np.unique(rrow)) else 1
            for _ in range(passes):
                left = ~used
                if (re_[left] - rs[left] + 1).sum() < p["min_pix"] or (rrow[left].max() - rrow[left].min()) < p["min_rows"]:
                    break
                before = used.sum()
                pts = np.asarray(_rows_to_curve(rrow, rs, re_, p, used), float)
                if used.sum() == before or len(pts) < 2:
                    break
                if pts[-1, 1] - pts[0, 1] >= p["min_rows"]:
                    raw.append(pts); rawcol.append(C[c])
    # one curve read from several colour layers (light / dark parts of one ink): pieces that run together are merged.
    # Two pieces are the same curve when, over the rows they share, most are within merge_px of each other.
    order_ = sorted(range(len(raw)), key=lambda i: -len(raw[i]))
    raw = [raw[i] for i in order_]; rawcol = [rawcol[i] for i in order_]
    prof = []
    for q in raw:
        r, i = np.unique(q[:, 1].astype(np.int64), return_index=True)
        prof.append((r, q[i, 0]))
    root = list(range(len(raw)))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]; a = root[a]
        return a
    for i in range(len(raw)):
        ri, xi = prof[i]
        for j in range(i + 1, len(raw)):
            rj, xj = prof[j]
            if ri[-1] < rj[0] or ri[0] > rj[-1]:
                continue
            com, ia, ib = np.intersect1d(ri, rj, assume_unique=True, return_indices=True)
            de = np.linalg.norm(rawcol[i] - rawcol[j])
            if de > p["merge_col_de"]:
                continue                                  # different inks: two curves running side by side
            px = p["merge_px"] if (p["merge_px_far"] is None or de <= 40) else p["merge_px_far"]
            if len(com) >= p["merge_min_rows"] and (np.abs(xi[ia] - xj[ib]) <= px).mean() >= p["merge_share"]:
                a_, b_ = find(i), find(j)
                if a_ != b_:
                    root[max(a_, b_)] = min(a_, b_)     # the longer piece (lower index) stays the root
    groups = {}
    for i in range(len(raw)):
        groups.setdefault(find(i), []).append(i)
    merged = []
    for g in groups.values():
        taken, pts = set(), []
        for i in g:                                   # longest first: a row keeps the points of the longest piece
            q = raw[i]; rows = q[:, 1].astype(np.int64)
            new = ~np.isin(rows, list(taken)) if taken else np.ones(len(q), bool)
            pts.append(q[new]); taken.update(rows[new].tolist())
        P = np.concatenate(pts)
        merged.append(P[np.argsort(P[:, 1], kind="stable")])
    raw = merged
    keep = range(len(raw))
    curves = []
    for i in keep:
        pts = raw[i]
        cut = np.flatnonzero(np.diff(pts[:, 1]) > p["part_gap"]) + 1
        cur = []
        for part in np.split(pts, cut):
            if len(part) < 2:
                continue
            q = approximate_polygon(part, p["simplify"]) if p["simplify"] else part
            q = np.rint(q).astype(int)
            seg = np.r_[0.0, np.cumsum(np.hypot(np.diff(q[:, 0]), np.diff(q[:, 1])))]
            for piece in np.split(q, np.flatnonzero(np.diff(seg // 1_900_000) > 0) + 1):
                if len(piece) < 2:
                    continue
                if cur:
                    cur.append(None)
                cur += piece.tolist()
        if sum(v is not None for v in cur) >= 2:
            curves.append(cur)
    curves.sort(key=lambda c: -len(c))
    return curves[:p["max_curves"]]
