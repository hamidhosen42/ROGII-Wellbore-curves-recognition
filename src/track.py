"""Row-wise multi-curve tracker: mask (or probability >= thr) -> curves.

Every annotated curve is a function of depth (b12 val40: 0 % of curves ever go up by more than 2 px), so a curve
is one track that moves down the image row by row. In each row the mask is a set of runs (x intervals). Active
tracks predict their x from their last x and slope; each track takes the nearest run inside its gate. Several tracks
may share one run (curves crossing or touching): they then coast on their own slope through it instead of being
merged. Runs no track takes start new tracks. A track that sees nothing for MAX_GAP rows ends.

track_curves(mask, **kw) -> list of curves, each a list of [x, y] ints with None between parts (competition format).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

_K8 = np.ones((3, 3), bool)

DEFAULTS = dict(gate=6.0, gate_slope=1.5, max_gap=40, min_rows=80, wide=6, alpha=0.3, part_gap=40, simplify=1.0,
                share_kill=0, skel=True, join_r=10, group_min_pix=800)


def clean(mask, skel=True, join_r=10, group_min_pix=800):
    """skeleton (1 px lines) without the small specks: skeleton pixels whose join_r-dilated group holds fewer than
    group_min_pix skeleton pixels are dropped (same rule as link.trace_window_tour, but over the whole well)"""
    m = skeletonize(mask) if skel else np.asarray(mask, bool)
    if group_min_pix and m.any():
        near, n = ndi.label(ndi.binary_dilation(m, structure=_K8, iterations=join_r) if join_r else m, structure=_K8)
        cnt = np.bincount(near[m], minlength=n + 1)
        m = m & (cnt[near] >= group_min_pix)
    return m


def runs_of(mask):
    """(y, x_start, x_end) of every horizontal run of True pixels, row-major order (ends inclusive)"""
    H, W = mask.shape
    m = np.zeros((H, W + 2), np.int8)
    m[:, 1:-1] = mask
    d = np.diff(m, axis=1)
    ys, xs = np.nonzero(d == 1)
    _, xe = np.nonzero(d == -1)
    return ys, xs, xe - 1


class _Track:
    __slots__ = ("pts", "x", "v", "y", "shared", "born")

    def __init__(self, x, y, pts):
        self.pts, self.x, self.v, self.y, self.shared, self.born = pts, float(x), 0.0, y, 0, y


def track_curves(mask, **kw):
    p = dict(DEFAULTS, **kw)
    ys, xs, xe = runs_of(clean(mask, p["skel"], p["join_r"], p["group_min_pix"]))
    if len(ys) == 0:
        return []
    bounds = np.flatnonzero(np.r_[True, ys[1:] != ys[:-1], True])
    active, done = [], []
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        y = int(ys[b0])
        rs, re_ = xs[b0:b1], xe[b0:b1]
        # close tracks that have been silent too long
        keep = []
        for t in active:
            (keep if y - t.y <= p["max_gap"] else done).append(t)
        active = keep
        # tracks -> runs: one-to-one first (closest pairs first), so two close curves do not both take the same run
        # and leave the other run to a new (duplicate) track; a track left over may then share a run (crossing)
        owners = [[] for _ in range(len(rs))]
        cand, best = [], {}
        for ti, t in enumerate(active):
            dy = y - t.y
            xp = t.x + t.v * dy
            gate = p["gate"] + p["gate_slope"] * abs(t.v) * dy + 0.5 * (dy - 1)
            dist = np.where(xp < rs, rs - xp, np.where(xp > re_, xp - re_, 0.0))
            ok = np.flatnonzero(dist <= gate)
            for j in ok:
                cand.append((float(dist[j]), ti, int(j), xp))
            if len(ok):
                j = int(ok[np.argmin(dist[ok])]); best[ti] = (j, xp)
        cand.sort(key=lambda c: c[0])
        took = set()
        for d, ti, j, xp in cand:
            if ti in took or owners[j]:
                continue
            owners[j].append((active[ti], xp)); took.add(ti)
        for ti, (j, xp) in best.items():
            if ti not in took:
                owners[j].append((active[ti], xp))
        for j, own in enumerate(owners):
            s, e = float(rs[j]), float(re_[j])
            if not own:                                     # nobody wanted this run: a new curve starts here
                active.append(_Track((s + e) / 2, y, [[(s + e) / 2, y]]))
                continue
            if len(own) == 1:
                t, xp = own[0]
                if e - s + 1 <= p["wide"]:
                    xn = (s + e) / 2
                    t.pts.append([xn, y])
                else:                                       # wide run = steep stretch: enter at the side nearest us
                    near, far = (s, e) if abs(s - t.x) <= abs(e - t.x) else (e, s)
                    t.pts.append([near, y]); t.pts.append([far, y]); xn = far
                dy = y - t.y
                t.v = (1 - p["alpha"]) * t.v + p["alpha"] * (xn - t.x) / dy
                t.x, t.y, t.shared = xn, y, 0
            else:                                           # crossing / touching: coast on the own slope, clamped
                for t, xp in own:
                    xn = min(max(xp, s), e)
                    t.pts.append([xn, y]); t.x, t.y = xn, y; t.shared += 1
                if p["share_kill"]:                         # long co-travel = the same curve twice: drop the younger
                    own.sort(key=lambda o: o[0].born)
                    for t, _ in own[1:]:
                        if t.shared > p["share_kill"]:
                            active.remove(t)
    done += active
    curves = []
    for t in done:
        P = np.asarray(t.pts, float)
        if P[-1, 1] - P[0, 1] < p["min_rows"]:
            continue
        cut = np.flatnonzero(np.diff(P[:, 1]) > p["part_gap"]) + 1
        cur = []
        for part in np.split(P, cut):
            if len(part) < 2:
                continue
            q = approximate_polygon(part, p["simplify"]) if p["simplify"] else part
            if cur:
                cur.append(None)
            cur += np.rint(q).astype(int).tolist()
        if sum(c is not None for c in cur) >= 2:
            curves.append(cur)
    curves.sort(key=lambda c: -len(c))
    return curves[:300]
