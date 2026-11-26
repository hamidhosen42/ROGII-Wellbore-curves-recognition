"""Binary curve mask -> list of polylines (the competition's `curves` format).

The metric scores 1600-row windows aligned to multiples of 1600, so every window is traced on its own:
cutting curves exactly at window borders costs nothing.

Per window: skeleton -> graph (edges between junctions/endpoints) -> edges paired through junctions by
straightest continuation -> chains -> polylines.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

WINDOW = 1600
MARGIN = 24          # context rows added above/below a window before skeletonising
_K8 = np.ones((3, 3), np.uint8)
_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _order_edge(pix):
    """Order the pixels of a simple 8-connected path (set of (r, c)) from one end to the other."""
    s = set(pix)
    nb = {p: [(p[0] + dr, p[1] + dc) for dr, dc in _OFFS if (p[0] + dr, p[1] + dc) in s] for p in s}
    ends = [p for p, n in nb.items() if len(n) <= 1]
    start = ends[0] if ends else next(iter(s))
    out, seen, cur = [start], {start}, start
    while True:
        nxt = [q for q in nb[cur] if q not in seen]
        if not nxt:
            break
        # prefer 4-neighbours so diagonal shortcuts do not skip pixels
        nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
        cur = nxt[0]
        seen.add(cur)
        out.append(cur)
    return out


def _direction(path, at_start, k=12):
    """Unit vector pointing out of the edge at the given end (rows, cols)."""
    p = np.asarray(path[:k] if at_start else path[::-1][:k], float)
    if len(p) < 2:
        return np.zeros(2)
    v = p[0] - p[-1]
    n = np.hypot(*v)
    return v / n if n else v


def trace_window(m, min_edge=3, max_turn_cos=-0.3):
    """m: bool array (rows, cols). Returns a list of polylines, each an (n, 2) array of (row, col)."""
    if not m.any():
        return []
    sk = skeletonize(m)
    deg = ndi.convolve(sk.astype(np.uint8), _K8, mode="constant") - 1
    junc = sk & (deg >= 3)
    edges_mask = sk & ~junc
    lab, n = ndi.label(edges_mask, structure=_K8)
    if n == 0:
        return []
    objs = ndi.find_objects(lab)
    paths = []
    for i, sl in enumerate(objs, 1):
        rr, cc = np.nonzero(lab[sl] == i)
        pix = list(zip((rr + sl[0].start).tolist(), (cc + sl[1].start).tolist()))
        if len(pix) < min_edge:
            continue
        paths.append(_order_edge(pix))

    # junction clusters and the edge ends touching them
    jl, nj = ndi.label(ndi.binary_dilation(junc, structure=_K8), structure=_K8)
    touch = {}
    for e, path in enumerate(paths):
        for at_start in (True, False):
            r, c = path[0] if at_start else path[-1]
            j = jl[r, c]
            if j:
                touch.setdefault(j, []).append((e, at_start))

    # pair edge ends through each junction: most opposite directions first (= straightest continuation)
    link = {}
    for j, ends in touch.items():
        cand = []
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                ea, eb = ends[a], ends[b]
                if ea[0] == eb[0]:
                    continue
                cos = float(np.dot(_direction(paths[ea[0]], ea[1]), _direction(paths[eb[0]], eb[1])))
                if cos <= max_turn_cos:
                    cand.append((cos, ea, eb))
        cand.sort(key=lambda t: t[0])
        used = set()
        for _, ea, eb in cand:
            if ea in used or eb in used:
                continue
            used.add(ea); used.add(eb)
            link[ea] = eb; link[eb] = ea

    # walk chains
    seen = set()
    out = []
    for e in range(len(paths)):
        if e in seen:
            continue
        # go to one free end of the chain
        cur, at_start = e, True
        visited = {e}
        while (cur, at_start) in link:
            nxt, nxt_start = link[(cur, at_start)]
            if nxt in visited:
                break
            visited.add(nxt)
            cur, at_start = nxt, not nxt_start
        # now walk from (cur, at_start) to the other side
        chain_pts = []
        seen_chain = set()
        while cur not in seen_chain:
            seen_chain.add(cur)
            seen.add(cur)
            pts = paths[cur] if at_start else paths[cur][::-1]
            chain_pts.extend(pts)
            key = (cur, not at_start)
            if key not in link:
                break
            nxt, nxt_start = link[key]
            cur, at_start = nxt, nxt_start
        out.append(np.asarray(chain_pts, float))
    return out


def _tour(pix):
    """Depth-first tour over a connected pixel set: walks out along every spike and back, so the whole set is one
    continuous path (every point lies on the curve). The branch reaching lowest is walked last (trunk once)."""
    nb = {p: [(p[0] + dr, p[1] + dc) for dr, dc in _OFFS if (p[0] + dr, p[1] + dc) in pix] for p in pix}
    start = min(pix)                                   # topmost (then leftmost) pixel
    parent, q, k = {start: None}, [start], 0
    while k < len(q):
        p = q[k]; k += 1
        for nq in nb[p]:
            if nq not in parent:
                parent[nq] = p
                q.append(nq)
    children = {}
    for p in q[1:]:
        children.setdefault(parent[p], []).append(p)
    low = {}
    for p in reversed(q):
        low[p] = max([p[0]] + [low[c] for c in children.get(p, [])])
    order = lambda p: iter(sorted(children.get(p, []), key=lambda c: low[c]))
    path, stack = [start], [(start, order(start))]
    while stack:
        p, it = stack[-1]
        c = next(it, None)
        if c is None:
            stack.pop()
            if stack:
                path.append(stack[-1][0])
            continue
        path.append(c)
        stack.append((c, order(c)))
    last = max(range(len(path)), key=lambda j: (path[j][0], -j))   # the walk back up from the lowest end adds nothing
    return np.asarray(path[:last + 1], float)


def _n_curves(pix):
    """Estimated number of curves in a component: median number of separate skeleton runs per row."""
    rows = {}
    for r, c in pix:
        rows.setdefault(r, []).append(c)
    runs = [1 + int(np.count_nonzero(np.diff(np.sort(cs)) > 2)) for cs in rows.values()]
    return int(np.median(runs)) if runs else 1


def _parts(pix, min_pix):
    """Connected (8-neighbour) subsets of a pixel set, each toured; ordered top to bottom."""
    pix = set(pix)
    out = []
    while pix:
        seed = pix.pop()
        comp, stack = {seed}, [seed]
        while stack:
            p = stack.pop()
            for dr, dc in _OFFS:
                q = (p[0] + dr, p[1] + dc)
                if q in pix:
                    pix.discard(q); comp.add(q); stack.append(q)
        if len(comp) >= min_pix:
            out.append(_tour(comp))
    return sorted(out, key=lambda a: a[0, 0])


def _color_split(pix, rgb, k, min_de=60.0, min_share=0.12):
    """Split a component's skeleton pixels by ink colour into k groups; None if the colours are not distinct."""
    from scipy.cluster.vq import kmeans2
    from skimage.color import rgb2lab
    P = np.array(sorted(pix))
    lab = rgb2lab(rgb[P[:, 0], P[:, 1]][None].astype(np.float64) / 255.0)[0]
    feat = lab * np.array([0.5, 1.0, 1.0])           # lightness matters less than hue (scan brightness varies)
    best = None
    for kk in range(min(k, 4), 1, -1):
        cent, lbl = kmeans2(feat, kk, minit="++", seed=0)
        share = np.bincount(lbl, minlength=kk) / len(lbl)
        d = np.sqrt(((cent[:, None] - cent[None]) ** 2).sum(-1))[np.triu_indices(kk, 1)]
        if share.min() >= min_share and d.min() >= min_de:
            best = lbl
            break
    if best is None:
        return None
    return [[tuple(p) for p in P[best == g]] for g in range(best.max() + 1)]


def trace_window_tour(m, rgb=None, min_pix=20, color=True, min_de=60.0, min_share=0.12, labels=None, max_dup=12,
                      join_r=0, group_min_pix=0):
    """One curve per connected skeleton component (a tour). Returns a list of (parts, k): parts = list of (n, 2)
    arrays of (row, col) that form one curve (gaps between them); k = estimated number of curves it holds.
    With rgb, a component holding k > 1 curves is split by ink colour when the colours are distinct."""
    if not m.any():
        return []
    sk = skeletonize(m)
    lab, n = ndi.label(sk, structure=_K8)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        rr, cc = np.nonzero(lab[sl] == i)
        if len(rr) < min_pix:
            continue
        pix = set(zip((rr + sl[0].start).tolist(), (cc + sl[1].start).tolist()))
        k = _n_curves(pix)
        if labels is not None:          # oracle experiment: number of annotated curves (label ids) in the component
            comp = ndi.binary_dilation(lab[sl] == i, iterations=2) & (labels[sl] > 0)
            v, c = np.unique(labels[sl][comp], return_counts=True)
            k = min(max_dup, max(1, int((c >= 0.03 * c.sum()).sum())))
        groups = _color_split(pix, rgb, k, min_de, min_share) if (color and rgb is not None and k > 1) else None
        if groups:
            for g in groups:
                parts = _parts(g, min_pix)
                if parts:
                    out.append((parts, 1))
        else:
            out.append(([_tour(pix)], k))
    if join_r and out:
        # dashed / dotted curves: components that come within join_r px of each other become one curve (gaps = null)
        near, _ = ndi.label(ndi.binary_dilation(sk, structure=_K8, iterations=join_r), structure=_K8)
        grouped = {}
        for parts, k in out:
            r, c = parts[0][0].astype(int)
            g = grouped.setdefault(near[r, c], [[], 1])
            g[0].extend(parts); g[1] = max(g[1], k)
        out = [(sorted(ps, key=lambda a: a[:, 0].min()), k) for ps, k in grouped.values()
               if sum(len(a) for a in ps) >= group_min_pix]
    return out


TRACERS = {"pair": trace_window, "tour": trace_window_tour}


def _simplify(p, tol=1.0):
    """Ramer-Douglas-Peucker on (n, 2); keeps the shape within tol px and makes rows much smaller."""
    if len(p) < 3:
        return p
    keep = np.zeros(len(p), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        d = p[b] - p[a]
        n = np.hypot(*d)
        seg = p[a + 1:b] - p[a]
        dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / n if n else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[keep]


def pack(windows, max_curves=300):
    """windows: list (one per 1600-row window) of lists of pieces ([[x, y], ...]).
    The k-th piece of every window goes into curve k, the pieces separated by null (a gap). The metric scores
    every window on its own, so this changes no score but keeps a tall well under the 300-curve limit."""
    n = min(max_curves, max((len(w) for w in windows), default=0))
    curves = [[] for _ in range(n)]
    for w in windows:
        # longest pieces first, so that the limit drops the shortest ones
        for k, piece in enumerate(sorted(w, key=len, reverse=True)[:n]):
            if curves[k]:
                curves[k].append(None)
            curves[k].extend(piece)
    return curves


def mask_to_curves(mask, rgb=None, min_len=40, tracer="tour", dup=0, labels=None, simplify_tol=1.0, **kw):
    """mask: 2-D bool/0-1 array of the whole well; rgb: (H, W, 3) uint8 scan or None.
    Returns curves as lists of [x, y] ints (competition format).
    dup > 0: a component estimated to hold k > 1 curves (and not split by colour) is output min(k, dup) times."""
    H = mask.shape[0]
    windows = []
    for y0 in range(0, H, WINDOW):
        curves = []
        windows.append(curves)
        a, b = max(0, y0 - MARGIN), min(H, y0 + WINDOW + MARGIN)
        win = np.asarray(mask[a:b], bool)
        if tracer == "tour":
            if labels is not None:
                kw["labels"] = labels[a:b]
            res = trace_window_tour(win, None if rgb is None else rgb[a:b], **kw)
        else:
            res = [([p], 1) for p in TRACERS[tracer](win, **kw)]
        for parts, k in res:
            piece = []
            for p in parts:
                p = p.copy()
                p[:, 0] += a
                # keep the part inside this window only (window borders are free cuts for the metric);
                # where it leaves the window and comes back, the pieces stay one curve separated by null
                idx = np.flatnonzero((p[:, 0] >= y0) & (p[:, 0] <= min(H - 1, y0 + WINDOW)))
                for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                    if len(seg) < 2:
                        continue
                    if piece:
                        piece.append(None)
                    piece += [[int(round(c)), int(round(r))] for r, c in _simplify(p[seg], simplify_tol)]
            if sum(q is not None for q in piece) and len([q for q in piece if q]) >= 2:
                curves += [piece] * (min(k, dup) if dup and k > 1 else 1)
    return pack(windows)
