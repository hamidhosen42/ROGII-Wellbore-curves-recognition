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
                part_gap=60, simplify=1.0, max_curves=300, grey_chroma=12.0, seed=0, merge_px=10.0, merge_share=0.5, merge_min_rows=30, multi_gap=20, multi_share=0.3, merge_col_de=1e9, merge_px_far=None,
                emb_w=0.0, emb_alpha=0.1, emb_veto=None, emb_r=0,
                emb_split=None, emb_band=100, emb_link=None, emb_gap=3)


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


def _rows_to_curve(ys, x0, x1, p, used, remb=None, pe=None):
    """one curve through the runs of a group (sorted by row): in every row the cluster of runs (runs <= 3 px apart)
    nearest the last x is taken; other clusters are left for another curve (two curves of the same colour).
    A wide cluster is a spike: enter near the last x, leave at the far end. Marks the runs it takes in `used`."""
    pts, last, ema = [], None, None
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
            cm = [None] * len(cl)
            if remb is not None:                          # [E15] mean embedding of each cluster of runs (nan: none)
                for t, c in enumerate(cl):
                    v = remb[c]; v = v[~np.isnan(v[:, 0])]
                    cm[t] = v.mean(0) if len(v) else None
            if last is None:
                t_ = 0
            else:
                def cost(t):
                    c = cl[t]; d = max(0, x0[c[0]] - last, last - x1[c[-1]])
                    if ema is not None and cm[t] is not None and len(cl) > 1:
                        d += p["emb_w"] * float(np.linalg.norm(cm[t] - ema))
                    return d
                t_ = min(range(len(cl)), key=cost)
            pick = cl[t_]
            if cm[t_] is not None:
                ema = cm[t_] if ema is None else (1 - p["emb_alpha"]) * ema + p["emb_alpha"] * cm[t_]
            for k in pick:
                used[k] = True
            a, b = int(x0[pick[0]]), int(x1[pick[-1]])
            y = int(ys[i])
            if b - a + 1 <= p["wide"] or last is None:
                x = (a + b) / 2.0; pts.append((x, y)); last = x; k_ = 1
            else:
                near, far = (a, b) if abs(a - last) <= abs(b - last) else (b, a)
                pts.append((float(near), y)); pts.append((float(far), y)); last = float(far); k_ = 2
            if pe is not None:
                pe.extend([ema] * k_)
        i = j
    return pts


def _emb_tracks(py, pe, p):
    """[E15] split the pixels of one colour layer into instance tracks: in every band of emb_band rows the embeddings are
    clustered (greedy mean-shift, radius emb_split); band clusters are chained to the track whose last centroid is
    nearest (< emb_link, seen within emb_gap bands). Pixels without an embedding get track -1."""
    d0 = p["emb_split"]; dl = p["emb_link"] if p["emb_link"] is not None else d0
    tr = np.full(len(py), -1, np.int64)
    ok = ~np.isnan(pe[:, 0])
    band = py // p["emb_band"]
    idx = np.flatnonzero(ok)
    if not len(idx):
        return tr
    bounds = np.flatnonzero(np.r_[True, band[idx][1:] != band[idx][:-1], True])
    tracks = []                                        # [centroid, last band]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        ii = idx[b0:b1]; e = pe[ii]; bnd = band[ii[0]]
        lab = np.full(len(ii), -1); cents = []
        for _ in range(12):
            free = np.flatnonzero(lab < 0)
            if not len(free):
                break
            c = e[free[0]]
            for _ in range(3):
                m = free[np.linalg.norm(e[free] - c, axis=1) < d0]
                if not len(m):
                    break
                c = e[m].mean(0)
            m = free[np.linalg.norm(e[free] - c, axis=1) < d0]
            if not len(m):
                m = free[:1]
            lab[m] = len(cents); cents.append(c)
        if (lab < 0).any():                            # leftovers: nearest cluster
            C_ = np.stack(cents); f = lab < 0
            lab[f] = np.linalg.norm(e[f][:, None] - C_[None], axis=2).argmin(1)
        taken = set()
        order = np.argsort([-np.sum(lab == k) for k in range(len(cents))])
        for k in order:
            c = e[lab == k].mean(0)
            best, bd = -1, dl
            for t, (tc, tb) in enumerate(tracks):
                if t in taken or bnd - tb > p["emb_gap"]:
                    continue
                dd = float(np.linalg.norm(c - tc))
                if dd < bd:
                    best, bd = t, dd
            if best < 0:
                tracks.append([c, bnd]); best = len(tracks) - 1
            else:
                tracks[best] = [0.5 * tracks[best][0] + 0.5 * c, bnd]
            taken.add(best)
            tr[ii[lab == k]] = best
    return tr


def colour_row_curves(mask, rgb, **kw):
    extra = kw.pop('extra', None)                       # optional thin pixels OR-ed into the skeleton (e.g. prob ridge)
    emb = kw.pop('emb', None)                           # [E15] optional (y, x, e float D) embeddings at skeleton pixels
    p = dict(DEFAULTS, **kw)
    sk = skeletonize(np.asarray(mask, bool))
    if extra is not None:
        sk = sk | extra
    ys, xs = np.nonzero(sk)
    if len(ys) == 0:
        return []
    E = None
    if emb is not None and (p["emb_w"] > 0 or p["emb_veto"] is not None or p["emb_split"] is not None):
        ey, ex, ee = emb
        W_ = int(max(xs.max(), ex.max() if len(ex) else 0)) + 1
        ek = ey.astype(np.int64) * W_ + ex; o = np.argsort(ek); ek = ek[o]
        sk_k = ys.astype(np.int64) * W_ + xs
        pos = np.clip(np.searchsorted(ek, sk_k), 0, max(0, len(ek) - 1))
        hit = (ek[pos] == sk_k) if len(ek) else np.zeros(len(sk_k), bool)
        E = np.full((len(ys), ee.shape[1]), np.nan, np.float32); E[hit] = ee[o[pos[hit]]]
        if p["emb_r"] > 0 and len(ek):                  # [E15] embedding from another map: nearest pixel within emb_r px
            r_ = int(p["emb_r"])
            offs = sorted(((dy, dx) for dy in range(-r_, r_ + 1) for dx in range(-r_, r_ + 1) if (dy, dx) != (0, 0)
                           and dy * dy + dx * dx <= r_ * r_), key=lambda t: t[0] ** 2 + t[1] ** 2)
            for dy, dx in offs:
                miss_ = np.flatnonzero(~hit)
                if not len(miss_):
                    break
                kk = (ys[miss_].astype(np.int64) + dy) * W_ + xs[miss_] + dx
                ps = np.clip(np.searchsorted(ek, kk), 0, len(ek) - 1); ok = ek[ps] == kk
                E[miss_[ok]] = ee[o[ps[ok]]]; hit[miss_[ok]] = True
    lab = rgb2lab(rgb[ys, xs][None].astype(np.float32) / 255.0)[0]
    f = lab * np.array([p["l_weight"], 1.0, 1.0], np.float32)
    C = _palette(f, p["k"], p["merge_de"], p["seed"])
    lbl = ((f[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * p["join_x"] + 1, 2 * p["join_y"] + 1))
    raw, rawcol, rawemb = [], [], []
    layers = [(c, lbl == c) for c in range(len(C))]
    if E is not None and p["emb_split"] is not None:   # [E15] colour layer -> instance tracks
        split = []
        for c, sel in layers:
            if sel.sum() < p["min_pix"]:
                continue
            ii = np.flatnonzero(sel); t = _emb_tracks(ys[ii], E[ii], p)
            for k in np.unique(t):
                m = np.zeros(len(ys), bool); m[ii[t == k]] = True
                split.append((c, m))
        layers = split
    for c, sel in layers:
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
        ge = E[sel][order] if E is not None else None
        bounds = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            if b1 - b0 < p["min_pix"]:
                continue
            ry, rx = gy[b0:b1], gx[b0:b1]
            if ry[-1] - ry[0] < p["min_rows"]:
                continue
            brk = np.flatnonzero(np.r_[True, (ry[1:] != ry[:-1]) | (rx[1:] != rx[:-1] + 1)])
            rs = rx[brk]; re_ = rx[np.r_[brk[1:] - 1, len(rx) - 1]]; rrow = ry[brk]
            remb = None
            if ge is not None:                            # [E15] mean embedding per run (nan where no pixel has one)
                q = ge[b0:b1]; ok = ~np.isnan(q[:, 0])
                sm = np.add.reduceat(np.where(ok[:, None], q, 0), brk, axis=0); cnt = np.add.reduceat(ok.astype(np.float32), brk)
                with np.errstate(invalid="ignore", divide="ignore"):
                    remb = sm / cnt[:, None]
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
                pe = [] if remb is not None else None
                pts = np.asarray(_rows_to_curve(rrow, rs, re_, p, used, remb, pe), float)
                if used.sum() == before or len(pts) < 2:
                    break
                if pts[-1, 1] - pts[0, 1] >= p["min_rows"]:
                    raw.append(pts); rawcol.append(C[c])
                    if pe is not None:
                        D_ = remb.shape[1]
                        rawemb.append(np.array([v if v is not None else np.full(D_, np.nan) for v in pe], np.float32))
                    else:
                        rawemb.append(None)
    # one curve read from several colour layers (light / dark parts of one ink): pieces that run together are merged.
    # Two pieces are the same curve when, over the rows they share, most are within merge_px of each other.
    order_ = sorted(range(len(raw)), key=lambda i: -len(raw[i]))
    raw = [raw[i] for i in order_]; rawcol = [rawcol[i] for i in order_]; rawemb = [rawemb[i] for i in order_]
    prof = []
    for q, qe in zip(raw, rawemb):
        r, i = np.unique(q[:, 1].astype(np.int64), return_index=True)
        prof.append((r, q[i, 0], qe[i] if qe is not None else None))
    root = list(range(len(raw)))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]; a = root[a]
        return a
    for i in range(len(raw)):
        ri, xi, ei = prof[i]
        for j in range(i + 1, len(raw)):
            rj, xj, ej = prof[j]
            if ri[-1] < rj[0] or ri[0] > rj[-1]:
                continue
            com, ia, ib = np.intersect1d(ri, rj, assume_unique=True, return_indices=True)
            de = np.linalg.norm(rawcol[i] - rawcol[j])
            if de > p["merge_col_de"]:
                continue                                  # different inks: two curves running side by side
            px = p["merge_px"] if (p["merge_px_far"] is None or de <= 40) else p["merge_px_far"]
            if len(com) >= p["merge_min_rows"] and (np.abs(xi[ia] - xj[ib]) <= px).mean() >= p["merge_share"]:
                if p["emb_veto"] is not None and ei is not None and ej is not None:   # [E15] different instances: no merge
                    dd = np.linalg.norm(ei[ia] - ej[ib], axis=1); dd = dd[~np.isnan(dd)]
                    if len(dd) >= 10 and np.median(dd) > p["emb_veto"]:
                        continue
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
