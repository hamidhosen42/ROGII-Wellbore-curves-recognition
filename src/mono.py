"""Monotone path decomposition: skeleton -> one path per curve.

Every annotated curve is a function of depth (never goes up), so a curve is a downward path through the skeleton.
1. Runs: horizontal runs of skeleton pixels, one node each. Runs in consecutive rows that touch (8-connectivity) are
   linked. Chains of 1-parent/1-child runs are segments; segments meet at junctions (merges, splits, crossings).
2. Curves flow down the segment graph. At every junction the curves that arrive are matched to the segments that
   leave (Hungarian on colour + direction + position); a leftover arriving curve shares a segment (two curves
   touching or overlapping), a leftover leaving segment starts a new curve unless it is a short dead end (spur).
3. Curve pieces that end and restart a little lower at a similar x and colour are joined with a gap (None).
Unlike link.trace_window_tour (one tour per connected component), touching curves stay separate curves.

mono_curves(mask, rgb=None, **kw) -> curves in competition format.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2lab
from skimage.measure import approximate_polygon

from track import clean, runs_of

DEFAULTS = dict(skel=True, join_r=10, group_min_pix=1200, spur=25, dir_rows=20, w_dir=1.0, w_col=1.0, w_pos=0.5,
                gap=80, gap_dx=20.0, gap_de=45.0, min_rows=80, wide=6, simplify=1.0, max_curves=300, min_own=150)


def _graph(ys, x0, x1):
    """children / parents of every run (runs touching in the next / previous row, 8-connectivity)"""
    n = len(ys)
    children = [[] for _ in range(n)]
    parents = [[] for _ in range(n)]
    starts = np.flatnonzero(np.r_[True, ys[1:] != ys[:-1]])
    ends = np.r_[starts[1:], n]
    row_of = {int(ys[s]): (s, e) for s, e in zip(starts, ends)}
    for s, e in zip(starts, ends):
        nxt = row_of.get(int(ys[s]) + 1)
        if nxt is None:
            continue
        a, b = s, nxt[0]
        ea, eb = e, nxt[1]
        while a < ea and b < eb:                      # two pointers over x-sorted intervals
            if x0[a] <= x1[b] + 1 and x0[b] <= x1[a] + 1:
                children[a].append(b); parents[b].append(a)
            if x1[a] < x1[b]:
                a += 1
            else:
                b += 1
    return children, parents


def _segments(children, parents):
    n = len(children)
    seg = np.full(n, -1, np.int64)
    nodes = []
    for i in range(n):
        p = parents[i]
        if len(p) == 1 and len(children[p[0]]) == 1:
            seg[i] = seg[p[0]]; nodes[seg[i]].append(i)
        else:
            seg[i] = len(nodes); nodes.append([i])
    return seg, nodes


class _Curve:
    __slots__ = ("segs", "col", "ncol", "x", "y", "dx")

    def __init__(self):
        self.segs, self.col, self.ncol, self.x, self.y, self.dx = [], None, 0, 0.0, 0, 0.0


def mono_curves(mask, rgb=None, **kw):
    p = dict(DEFAULTS, **kw)
    sk = clean(mask, p["skel"], p["join_r"], p["group_min_pix"])
    ys, x0, x1 = runs_of(sk)
    if len(ys) == 0:
        return []
    xc = (x0 + x1) / 2.0
    children, parents = _graph(ys, x0, x1)
    seg, nodes = _segments(children, parents)
    S = len(nodes)
    top = np.array([ys[nd[0]] for nd in nodes]); bot = np.array([ys[nd[-1]] for nd in nodes])
    # colour of every segment: median Lab of its run centres
    if rgb is not None:
        lab = rgb2lab(rgb[ys, np.rint(xc).astype(int)][None].astype(np.float32) / 255.0)[0]
        col = np.array([np.median(lab[nd], 0) for nd in nodes])
    else:
        col = np.zeros((S, 3))
    # segment graph
    sch = [sorted({int(seg[c]) for c in children[nd[-1]]}) for nd in nodes]
    spar = [sorted({int(seg[q]) for q in parents[nd[0]]}) for nd in nodes]
    # reach: rows from a segment's top to the lowest row below it (spurs have a short reach)
    reach = (bot - top + 1).astype(float)
    for s in np.argsort(-top, kind="stable"):
        if sch[s]:
            reach[s] = bot[s] - top[s] + 1 + max(reach[c] for c in sch[s])

    def enter_dir(s):                                 # slope dx/dy over the first dir_rows rows of a segment path
        nd = nodes[s]; k = min(len(nd), p["dir_rows"])
        return (xc[nd[k - 1]] - xc[nd[0]]) / max(1, ys[nd[k - 1]] - ys[nd[0]])

    def walk(c, s):                                   # curve c takes segment s
        c.segs.append(s); nd = nodes[s]
        k = min(len(nd), p["dir_rows"])
        if len(nd) >= 3:
            c.dx = (xc[nd[-1]] - xc[nd[-k]]) / max(1, ys[nd[-1]] - ys[nd[-k]])
        c.x, c.y = xc[nd[-1]], ys[nd[-1]]

    inside = [[] for _ in range(S)]                   # curves that run through each segment
    curves = []
    # junctions: groups of starting segments that share parents (union-find over parent sets)
    root = list(range(S))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]; a = root[a]
        return a
    owner = {}
    for s in range(S):
        for q in spar[s]:
            if q in owner:
                ra, rb = find(owner[q]), find(s)
                if ra != rb:
                    root[ra] = rb
            else:
                owner[q] = s
    groups = {}
    for s in range(S):
        if spar[s]:
            groups.setdefault(find(s), []).append(s)
    events = sorted([(int(top[s]), "src", [s]) for s in range(S) if not spar[s]] +
                    [(int(min(top[o] for o in g)), "jun", g) for g in groups.values()], key=lambda e: e[0])
    for _, kind, outs in events:
        if kind == "src":
            s = outs[0]
            if reach[s] < p["spur"]:
                continue
            c = _Curve(); walk(c, s); c.col = col[s].copy(); c.ncol = len(nodes[s])
            inside[s].append(c); curves.append(c)
            continue
        ins = sorted({q for o in outs for q in spar[o]})
        arriving = [c for q in ins for c in inside[q]]
        arriving = list({id(c): c for c in arriving}.values())
        major = [o for o in outs if reach[o] >= p["spur"]]
        if not major:
            continue
        if arriving:
            cost = np.zeros((len(arriving), len(major)))
            for i, c in enumerate(arriving):
                for j, o in enumerate(major):
                    dy = max(1, top[o] - c.y)
                    pos = abs(xc[nodes[o][0]] - (c.x + c.dx * dy)) / 10.0
                    dirr = abs(np.arctan(enter_dir(o)) - np.arctan(c.dx))
                    dc = np.linalg.norm(col[o] - c.col) / 100.0 if rgb is not None else 0.0
                    cost[i, j] = p["w_dir"] * dirr + p["w_col"] * dc + p["w_pos"] * pos
            ri, cj = linear_sum_assignment(cost)
            got = set()
            for i, j in zip(ri, cj):
                c, o = arriving[i], major[j]
                walk(c, o); inside[o].append(c); got.add(i)
            for i, c in enumerate(arriving):          # more curves than branches: they share the best branch
                if i not in got:
                    o = major[int(np.argmin(cost[i]))]
                    walk(c, o); inside[o].append(c)
            taken = {major[j] for j in cj}
        else:
            taken = set()
        for o in major:                               # branches nobody took: new curves start there
            if o not in taken:
                c = _Curve(); walk(c, o); c.col = col[o].copy(); c.ncol = len(nodes[o])
                inside[o].append(c); curves.append(c)
        for o in major:                               # colour memory from segments a curve has to itself
            if len(inside[o]) == 1:
                c = inside[o][0]; w = len(nodes[o])
                c.col = (c.col * c.ncol + col[o] * w) / (c.ncol + w); c.ncol += w
    # a curve that owns too few rows (it only shadows other curves: a skeleton loop or a spur that came back) goes;
    # dropping one can make another curve the sole owner of a segment, so repeat, fewest own rows first
    import heapq
    rows = np.array([len(nd) for nd in nodes])
    idx = {id(c): k for k, c in enumerate(curves)}
    members = [[idx[id(c)] for c in inside[s]] for s in range(S)]
    cnt = np.array([len(m) for m in members])
    own = np.zeros(len(curves))
    for k, c in enumerate(curves):
        own[k] = sum(rows[s] for s in set(c.segs) if cnt[s] == 1)
    alive = set(range(len(curves)))
    heap = [(own[k], k) for k in alive]; heapq.heapify(heap)
    while heap:
        o, k = heapq.heappop(heap)
        if k not in alive or o != own[k]:
            continue
        if o >= p["min_own"]:
            break
        alive.discard(k)
        for s in set(curves[k].segs):
            cnt[s] -= 1
            if cnt[s] == 1:
                j = next(m for m in members[s] if m in alive)
                own[j] += rows[s]; heapq.heappush(heap, (own[j], j))
    curves = [curves[k] for k in sorted(alive)]
    # pieces -> point lists
    pieces = []
    for c in curves:
        pts = []
        for s in c.segs:
            for i in nodes[s]:
                if x1[i] - x0[i] + 1 > p["wide"] and pts:
                    near, far = (x0[i], x1[i]) if abs(x0[i] - pts[-1][0]) <= abs(x1[i] - pts[-1][0]) else (x1[i], x0[i])
                    pts.append((float(near), int(ys[i]))); pts.append((float(far), int(ys[i])))
                else:
                    pts.append((float(xc[i]), int(ys[i])))
        if pts:
            pieces.append({"pts": pts, "col": c.col, "top": pts[0][1], "bot": pts[-1][1]})
    # join pieces across gaps: an ending piece -> the closest piece starting a little lower (one-to-one, cheapest first)
    pieces.sort(key=lambda q: q["top"])
    tops = np.array([q["top"] for q in pieces])
    cand = []
    for i, a in enumerate(pieces):
        lo, hi = np.searchsorted(tops, a["bot"] + 1), np.searchsorted(tops, a["bot"] + p["gap"], side="right")
        for j in range(lo, hi):
            b = pieces[j]
            g = b["top"] - a["bot"]
            dx = abs(b["pts"][0][0] - a["pts"][-1][0])
            de = np.linalg.norm(b["col"] - a["col"]) if rgb is not None else 0.0
            if dx <= p["gap_dx"] + 0.3 * g and de <= p["gap_de"]:
                cand.append((dx / 10.0 + g / 40.0 + de / 50.0, i, j))
    cand.sort()
    nxt, prv = {}, set()
    for _, i, j in cand:
        if i in nxt or j in prv:
            continue
        nxt[i] = j; prv.add(j)
    out = []
    for i in range(len(pieces)):
        if i in prv:
            continue
        chain, k = [], i
        while k is not None:
            chain.append(pieces[k]["pts"]); k = nxt.get(k)
        if chain[-1][-1][1] - chain[0][0][1] < p["min_rows"]:
            continue
        cur = []
        for part in chain:
            P = np.asarray(part, float)
            if len(P) < 2:
                continue
            q = approximate_polygon(P, p["simplify"]) if p["simplify"] else P
            if cur:
                cur.append(None)
            cur += np.rint(q).astype(int).tolist()
        if sum(c is not None for c in cur) >= 2:
            out.append(cur)
    out.sort(key=lambda c: -len(c))
    return out[:p["max_curves"]]
