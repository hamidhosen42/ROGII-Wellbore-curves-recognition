# Built by kaggle/build_gpu.py - do not edit by hand.
"""Host U-Net (weights from the host's public notebook) -> probability once per test well -> several linking variants ->
one submission zip per variant. GPU in the main process; skeleton/linking in a CPU pool forked before CUDA starts.

Local check (CPU):  python kaggle/gpu_variants.py --data data --weights ref/host_out/unet.pt --limit 2
Kaggle: built by kaggle/build_gpu.py (host.py, link.py inlined; weights from the host notebook's output).
"""
import argparse, glob, json, os, sys, time, zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--weights", default=None)
ap.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "work/gpuv")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--procs", type=int, default=min(4, os.cpu_count() or 1))
ap.add_argument("--time_budget", type=float, default=10.5 * 3600)
ap.add_argument("--variants", default=None)
args, _ = ap.parse_known_args(sys.argv[1:] + ['--variants', '[{"name":"t1_thr40_g1200","method":"tour","thr":0.4,"kw":{"dup":0,"min_pix":10,"join_r":10,"group_min_pix":1200}},{"name":"t2_thr30_g800","method":"tour","thr":0.3,"kw":{"dup":0,"min_pix":10,"join_r":10,"group_min_pix":800}},{"name":"t3_thr50_g800","method":"tour","thr":0.5,"kw":{"dup":0,"min_pix":10,"join_r":10,"group_min_pix":800}},{"name":"t4_thr40_g800","method":"tour","thr":0.4,"kw":{"dup":0,"min_pix":10,"join_r":10,"group_min_pix":800}},{"name":"t5_dup2_thr15","method":"tour","thr":0.15,"kw":{"dup":2,"min_pix":10,"join_r":10,"group_min_pix":400}}]'])
os.makedirs(args.out, exist_ok=True)

DEFAULT_VARIANTS = [{"name": "submission", "method": "tour", "thr": 0.15,
                     "kw": {"dup": 2, "min_pix": 10, "join_r": 10, "group_min_pix": 400}}]
VARIANTS = json.loads(args.variants) if args.variants else DEFAULT_VARIANTS


def find(name, root="/kaggle/input"):
    for d, dirs, files in os.walk(root):
        if name in dirs or name in files:
            return os.path.join(d, name)


DATA = args.data or os.path.dirname(find("sample_submission.csv"))
WEIGHTS = args.weights or find("unet.pt")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [DATA, os.path.join(HERE, "..", "src")]
import metric  # noqa: E402
try:
    import host, link  # noqa: E401,E402
except ImportError:
    host = link = None
if link is None:
    import types as _types
    host = _types.ModuleType('host')
    exec(compile('"""The host\'s public baseline (asimandia/rogii-baseline-unet-2gpu-local), copied for local experiments.\n\nThe model, tiling and curves_from_mask are the host\'s code; the only change is that the linking constants are keyword\narguments (defaults = the host\'s values) so that they can be swept on cached probability maps.\n"""\nimport numpy as np\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom scipy.sparse import coo_matrix\nfrom scipy.sparse.csgraph import connected_components\nfrom skimage.measure import approximate_polygon\nfrom skimage.morphology import skeletonize\n\nTILE, OVERLAP, THRESHOLD = 1024, 32, 0.15\nMIN_LINK, MIN_TRACK, MAX_CURVES = 20, 100, 300\nGAP_MAX, COL_MAX = 1500, 110\n\n\ndef block(i, o):\n    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),\n                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))\n\n\nclass UNet(nn.Module):\n    def __init__(s, ch=(16, 32, 64, 128, 192)):\n        super().__init__()\n        s.enc = nn.ModuleList([block(3, ch[0])] + [block(ch[k], ch[k + 1]) for k in range(len(ch) - 1)])\n        s.dec = nn.ModuleList([block(ch[k + 1] + ch[k], ch[k]) for k in range(len(ch) - 1)])\n        s.out = nn.Conv2d(ch[0], 1, 1)\n\n    def forward(s, x):\n        x = (x - 0.5) / 0.5; f = []\n        for k, e in enumerate(s.enc):\n            x = e(x if k == 0 else F.max_pool2d(x, 2)); f.append(x)\n        x = f[-1]\n        for k in range(len(s.dec) - 1, -1, -1):\n            x = F.interpolate(x, size=f[k].shape[-2:], mode="bilinear", align_corners=False)\n            x = s.dec[k](torch.cat([x, f[k]], 1))\n        return s.out(x)\n\n\ndef load_model(path, device="cpu"):\n    net = UNet()\n    net.load_state_dict(torch.load(path, map_location=device))\n    return net.to(device).eval()                      # eval: BatchNorm uses its running statistics\n\n\n@torch.no_grad()\ndef predict(net, image, device="cpu", bs=4):\n    """Curve probability 0..255 for every pixel of an (H, W, 3) uint8 image (host\'s tiling)."""\n    H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP\n    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]\n    for b in range(0, len(tiles), bs):\n        sel = tiles[b:b + bs]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []\n        for j, (y, x) in enumerate(sel):\n            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)\n            crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]\n            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))\n        t = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255\n        p = (torch.sigmoid(net(t).float()) * 255).round().byte().cpu().numpy()[:, 0]\n        for j, (y, x) in enumerate(sel):\n            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]\n            out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]\n    return out\n\n\ndef curves_from_mask(mask, image, min_link=MIN_LINK, min_track=MIN_TRACK, max_curves=MAX_CURVES,\n                     gap_max=GAP_MAX, col_max=COL_MAX, dx_base=12.0, dx_slope=0.06, simplify=1.0):\n    H, W = mask.shape; ys, xs = np.nonzero(skeletonize(mask))\n    if len(ys) < min_link: return []\n    key = ys.astype(np.int64) * W + xs; n = len(key); edges = []\n    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):\n        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H); nk = key[ok] + dy * W + dx\n        pos = np.searchsorted(key, nk); pos[pos >= n] = n - 1; hit = key[pos] == nk\n        edges.append((np.flatnonzero(ok)[hit], pos[hit]))\n    a = np.concatenate([e[0] for e in edges]); b = np.concatenate([e[1] for e in edges])\n    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)\n    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)\n    nj = (deg[a] < 3) & (deg[b] < 3)\n    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)), directed=False)\n    order = np.argsort(chain, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)\n    size = np.bincount(comp); parts = {}\n    for g in groups:\n        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < min_link: continue\n        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), simplify)\n        if len(pts) >= 2: parts.setdefault(int(comp[g[0]]), []).append(pts)\n    comps = np.array(sorted(parts))\n    if len(comps) == 0: return []\n    root = {int(c): int(c) for c in comps}\n\n    def find_root(x):\n        while root[x] != x: root[x] = root[root[x]]; x = root[x]\n        return x\n    if len(comps) > 1 and gap_max > 0:\n        o = np.argsort(comp, kind="stable"); sc = comp[o]; st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]]); en = np.r_[st[1:], n] - 1\n        first = dict(zip(sc[st].tolist(), o[st].tolist())); last = dict(zip(sc[st].tolist(), o[en].tolist()))\n        fi = np.array([first[int(c)] for c in comps]); la = np.array([last[int(c)] for c in comps])\n        ty, tx, by, bx = ys[fi].astype(float), xs[fi].astype(float), ys[la].astype(float), xs[la].astype(float)\n        colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1) for k in range(3)], 1)[comps]\n        by_top = np.argsort(ty); tys = ty[by_top]; cand = []\n        for i in range(len(comps)):\n            js = by_top[np.searchsorted(tys, by[i] - 15):np.searchsorted(tys, by[i] + gap_max, side="right")]; js = js[js != i]\n            if len(js) == 0: continue\n            gap = np.maximum(ty[js] - by[i], 0); dx = np.abs(tx[js] - bx[i]); cd = np.linalg.norm(colour[js] - colour[i], axis=1)\n            m = (dx <= dx_base + dx_slope * gap) & (cd <= col_max)\n            cand += [(d + 0.05 * g_ + 0.3 * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]\n        cand.sort(); has_next, has_prev = set(), set()\n        for _, i, j in cand:\n            if i in has_next or j in has_prev: continue\n            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))\n            if ri == rj: continue\n            root[ri] = rj; has_next.add(i); has_prev.add(j)\n    tracks = {}\n    for c in comps: tracks.setdefault(find_root(int(c)), []).append(int(c))\n    items = sorted([(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= min_track], key=lambda t: -t[0])\n    out = []\n    for _, v in items[:max_curves]:\n        cur, first_part = [], True\n        for c in v:\n            for p in parts[c]:\n                if not first_part: cur.append(None)\n                first_part = False; cur += np.rint(p).astype(int).tolist()\n        out.append(cur)\n    return out\n', 'host.py', 'exec'), host.__dict__)
    sys.modules['host'] = host
    link = _types.ModuleType('link')
    exec(compile('"""Binary curve mask -> list of polylines (the competition\'s `curves` format).\n\nThe metric scores 1600-row windows aligned to multiples of 1600, so every window is traced on its own:\ncutting curves exactly at window borders costs nothing.\n\nPer window: skeleton -> graph (edges between junctions/endpoints) -> edges paired through junctions by\nstraightest continuation -> chains -> polylines.\n"""\nimport numpy as np\nfrom scipy import ndimage as ndi\nfrom skimage.morphology import skeletonize\n\nWINDOW = 1600\nMARGIN = 24          # context rows added above/below a window before skeletonising\n_K8 = np.ones((3, 3), np.uint8)\n_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]\n\n\ndef _order_edge(pix):\n    """Order the pixels of a simple 8-connected path (set of (r, c)) from one end to the other."""\n    s = set(pix)\n    nb = {p: [(p[0] + dr, p[1] + dc) for dr, dc in _OFFS if (p[0] + dr, p[1] + dc) in s] for p in s}\n    ends = [p for p, n in nb.items() if len(n) <= 1]\n    start = ends[0] if ends else next(iter(s))\n    out, seen, cur = [start], {start}, start\n    while True:\n        nxt = [q for q in nb[cur] if q not in seen]\n        if not nxt:\n            break\n        # prefer 4-neighbours so diagonal shortcuts do not skip pixels\n        nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))\n        cur = nxt[0]\n        seen.add(cur)\n        out.append(cur)\n    return out\n\n\ndef _direction(path, at_start, k=12):\n    """Unit vector pointing out of the edge at the given end (rows, cols)."""\n    p = np.asarray(path[:k] if at_start else path[::-1][:k], float)\n    if len(p) < 2:\n        return np.zeros(2)\n    v = p[0] - p[-1]\n    n = np.hypot(*v)\n    return v / n if n else v\n\n\ndef trace_window(m, min_edge=3, max_turn_cos=-0.3):\n    """m: bool array (rows, cols). Returns a list of polylines, each an (n, 2) array of (row, col)."""\n    if not m.any():\n        return []\n    sk = skeletonize(m)\n    deg = ndi.convolve(sk.astype(np.uint8), _K8, mode="constant") - 1\n    junc = sk & (deg >= 3)\n    edges_mask = sk & ~junc\n    lab, n = ndi.label(edges_mask, structure=_K8)\n    if n == 0:\n        return []\n    objs = ndi.find_objects(lab)\n    paths = []\n    for i, sl in enumerate(objs, 1):\n        rr, cc = np.nonzero(lab[sl] == i)\n        pix = list(zip((rr + sl[0].start).tolist(), (cc + sl[1].start).tolist()))\n        if len(pix) < min_edge:\n            continue\n        paths.append(_order_edge(pix))\n\n    # junction clusters and the edge ends touching them\n    jl, nj = ndi.label(ndi.binary_dilation(junc, structure=_K8), structure=_K8)\n    touch = {}\n    for e, path in enumerate(paths):\n        for at_start in (True, False):\n            r, c = path[0] if at_start else path[-1]\n            j = jl[r, c]\n            if j:\n                touch.setdefault(j, []).append((e, at_start))\n\n    # pair edge ends through each junction: most opposite directions first (= straightest continuation)\n    link = {}\n    for j, ends in touch.items():\n        cand = []\n        for a in range(len(ends)):\n            for b in range(a + 1, len(ends)):\n                ea, eb = ends[a], ends[b]\n                if ea[0] == eb[0]:\n                    continue\n                cos = float(np.dot(_direction(paths[ea[0]], ea[1]), _direction(paths[eb[0]], eb[1])))\n                if cos <= max_turn_cos:\n                    cand.append((cos, ea, eb))\n        cand.sort(key=lambda t: t[0])\n        used = set()\n        for _, ea, eb in cand:\n            if ea in used or eb in used:\n                continue\n            used.add(ea); used.add(eb)\n            link[ea] = eb; link[eb] = ea\n\n    # walk chains\n    seen = set()\n    out = []\n    for e in range(len(paths)):\n        if e in seen:\n            continue\n        # go to one free end of the chain\n        cur, at_start = e, True\n        visited = {e}\n        while (cur, at_start) in link:\n            nxt, nxt_start = link[(cur, at_start)]\n            if nxt in visited:\n                break\n            visited.add(nxt)\n            cur, at_start = nxt, not nxt_start\n        # now walk from (cur, at_start) to the other side\n        chain_pts = []\n        seen_chain = set()\n        while cur not in seen_chain:\n            seen_chain.add(cur)\n            seen.add(cur)\n            pts = paths[cur] if at_start else paths[cur][::-1]\n            chain_pts.extend(pts)\n            key = (cur, not at_start)\n            if key not in link:\n                break\n            nxt, nxt_start = link[key]\n            cur, at_start = nxt, nxt_start\n        out.append(np.asarray(chain_pts, float))\n    return out\n\n\ndef _tour(pix):\n    """Depth-first tour over a connected pixel set: walks out along every spike and back, so the whole set is one\n    continuous path (every point lies on the curve). The branch reaching lowest is walked last (trunk once)."""\n    nb = {p: [(p[0] + dr, p[1] + dc) for dr, dc in _OFFS if (p[0] + dr, p[1] + dc) in pix] for p in pix}\n    start = min(pix)                                   # topmost (then leftmost) pixel\n    parent, q, k = {start: None}, [start], 0\n    while k < len(q):\n        p = q[k]; k += 1\n        for nq in nb[p]:\n            if nq not in parent:\n                parent[nq] = p\n                q.append(nq)\n    children = {}\n    for p in q[1:]:\n        children.setdefault(parent[p], []).append(p)\n    low = {}\n    for p in reversed(q):\n        low[p] = max([p[0]] + [low[c] for c in children.get(p, [])])\n    order = lambda p: iter(sorted(children.get(p, []), key=lambda c: low[c]))\n    path, stack = [start], [(start, order(start))]\n    while stack:\n        p, it = stack[-1]\n        c = next(it, None)\n        if c is None:\n            stack.pop()\n            if stack:\n                path.append(stack[-1][0])\n            continue\n        path.append(c)\n        stack.append((c, order(c)))\n    last = max(range(len(path)), key=lambda j: (path[j][0], -j))   # the walk back up from the lowest end adds nothing\n    return np.asarray(path[:last + 1], float)\n\n\ndef _n_curves(pix):\n    """Estimated number of curves in a component: median number of separate skeleton runs per row."""\n    rows = {}\n    for r, c in pix:\n        rows.setdefault(r, []).append(c)\n    runs = [1 + int(np.count_nonzero(np.diff(np.sort(cs)) > 2)) for cs in rows.values()]\n    return int(np.median(runs)) if runs else 1\n\n\ndef _parts(pix, min_pix):\n    """Connected (8-neighbour) subsets of a pixel set, each toured; ordered top to bottom."""\n    pix = set(pix)\n    out = []\n    while pix:\n        seed = pix.pop()\n        comp, stack = {seed}, [seed]\n        while stack:\n            p = stack.pop()\n            for dr, dc in _OFFS:\n                q = (p[0] + dr, p[1] + dc)\n                if q in pix:\n                    pix.discard(q); comp.add(q); stack.append(q)\n        if len(comp) >= min_pix:\n            out.append(_tour(comp))\n    return sorted(out, key=lambda a: a[0, 0])\n\n\ndef _color_split(pix, rgb, k, min_de=60.0, min_share=0.12):\n    """Split a component\'s skeleton pixels by ink colour into k groups; None if the colours are not distinct."""\n    from scipy.cluster.vq import kmeans2\n    from skimage.color import rgb2lab\n    P = np.array(sorted(pix))\n    lab = rgb2lab(rgb[P[:, 0], P[:, 1]][None].astype(np.float64) / 255.0)[0]\n    feat = lab * np.array([0.5, 1.0, 1.0])           # lightness matters less than hue (scan brightness varies)\n    best = None\n    for kk in range(min(k, 4), 1, -1):\n        cent, lbl = kmeans2(feat, kk, minit="++", seed=0)\n        share = np.bincount(lbl, minlength=kk) / len(lbl)\n        d = np.sqrt(((cent[:, None] - cent[None]) ** 2).sum(-1))[np.triu_indices(kk, 1)]\n        if share.min() >= min_share and d.min() >= min_de:\n            best = lbl\n            break\n    if best is None:\n        return None\n    return [[tuple(p) for p in P[best == g]] for g in range(best.max() + 1)]\n\n\ndef trace_window_tour(m, rgb=None, min_pix=20, color=True, min_de=60.0, min_share=0.12, labels=None, max_dup=12,\n                      join_r=0, group_min_pix=0):\n    """One curve per connected skeleton component (a tour). Returns a list of (parts, k): parts = list of (n, 2)\n    arrays of (row, col) that form one curve (gaps between them); k = estimated number of curves it holds.\n    With rgb, a component holding k > 1 curves is split by ink colour when the colours are distinct."""\n    if not m.any():\n        return []\n    sk = skeletonize(m)\n    lab, n = ndi.label(sk, structure=_K8)\n    out = []\n    for i, sl in enumerate(ndi.find_objects(lab), 1):\n        rr, cc = np.nonzero(lab[sl] == i)\n        if len(rr) < min_pix:\n            continue\n        pix = set(zip((rr + sl[0].start).tolist(), (cc + sl[1].start).tolist()))\n        k = _n_curves(pix)\n        if labels is not None:          # oracle experiment: number of annotated curves (label ids) in the component\n            comp = ndi.binary_dilation(lab[sl] == i, iterations=2) & (labels[sl] > 0)\n            v, c = np.unique(labels[sl][comp], return_counts=True)\n            k = min(max_dup, max(1, int((c >= 0.03 * c.sum()).sum())))\n        groups = _color_split(pix, rgb, k, min_de, min_share) if (color and rgb is not None and k > 1) else None\n        if groups:\n            for g in groups:\n                parts = _parts(g, min_pix)\n                if parts:\n                    out.append((parts, 1))\n        else:\n            out.append(([_tour(pix)], k))\n    if join_r and out:\n        # dashed / dotted curves: components that come within join_r px of each other become one curve (gaps = null)\n        near, _ = ndi.label(ndi.binary_dilation(sk, structure=_K8, iterations=join_r), structure=_K8)\n        grouped = {}\n        for parts, k in out:\n            r, c = parts[0][0].astype(int)\n            g = grouped.setdefault(near[r, c], [[], 1])\n            g[0].extend(parts); g[1] = max(g[1], k)\n        out = [(sorted(ps, key=lambda a: a[:, 0].min()), k) for ps, k in grouped.values()\n               if sum(len(a) for a in ps) >= group_min_pix]\n    return out\n\n\nTRACERS = {"pair": trace_window, "tour": trace_window_tour}\n\n\ndef _simplify(p, tol=1.0):\n    """Ramer-Douglas-Peucker on (n, 2); keeps the shape within tol px and makes rows much smaller."""\n    if len(p) < 3:\n        return p\n    keep = np.zeros(len(p), bool)\n    keep[0] = keep[-1] = True\n    stack = [(0, len(p) - 1)]\n    while stack:\n        a, b = stack.pop()\n        if b <= a + 1:\n            continue\n        d = p[b] - p[a]\n        n = np.hypot(*d)\n        seg = p[a + 1:b] - p[a]\n        dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / n if n else np.hypot(seg[:, 0], seg[:, 1])\n        k = int(np.argmax(dist))\n        if dist[k] > tol:\n            keep[a + 1 + k] = True\n            stack += [(a, a + 1 + k), (a + 1 + k, b)]\n    return p[keep]\n\n\ndef pack(windows, max_curves=300):\n    """windows: list (one per 1600-row window) of lists of pieces ([[x, y], ...]).\n    The k-th piece of every window goes into curve k, the pieces separated by null (a gap). The metric scores\n    every window on its own, so this changes no score but keeps a tall well under the 300-curve limit."""\n    n = min(max_curves, max((len(w) for w in windows), default=0))\n    curves = [[] for _ in range(n)]\n    for w in windows:\n        # longest pieces first, so that the limit drops the shortest ones\n        for k, piece in enumerate(sorted(w, key=len, reverse=True)[:n]):\n            if curves[k]:\n                curves[k].append(None)\n            curves[k].extend(piece)\n    return curves\n\n\ndef mask_to_curves(mask, rgb=None, min_len=40, tracer="tour", dup=0, labels=None, simplify_tol=1.0, **kw):\n    """mask: 2-D bool/0-1 array of the whole well; rgb: (H, W, 3) uint8 scan or None.\n    Returns curves as lists of [x, y] ints (competition format).\n    dup > 0: a component estimated to hold k > 1 curves (and not split by colour) is output min(k, dup) times."""\n    H = mask.shape[0]\n    windows = []\n    for y0 in range(0, H, WINDOW):\n        curves = []\n        windows.append(curves)\n        a, b = max(0, y0 - MARGIN), min(H, y0 + WINDOW + MARGIN)\n        win = np.asarray(mask[a:b], bool)\n        if tracer == "tour":\n            if labels is not None:\n                kw["labels"] = labels[a:b]\n            res = trace_window_tour(win, None if rgb is None else rgb[a:b], **kw)\n        else:\n            res = [([p], 1) for p in TRACERS[tracer](win, **kw)]\n        for parts, k in res:\n            piece = []\n            for p in parts:\n                p = p.copy()\n                p[:, 0] += a\n                # keep the part inside this window only (window borders are free cuts for the metric);\n                # where it leaves the window and comes back, the pieces stay one curve separated by null\n                idx = np.flatnonzero((p[:, 0] >= y0) & (p[:, 0] <= min(H - 1, y0 + WINDOW)))\n                for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):\n                    if len(seg) < 2:\n                        continue\n                    if piece:\n                        piece.append(None)\n                    piece += [[int(round(c)), int(round(r))] for r, c in _simplify(p[seg], simplify_tol)]\n            if sum(q is not None for q in piece) and len([q for q in piece if q]) >= 2:\n                curves += [piece] * (min(k, dup) if dup and k > 1 else 1)\n    return pack(windows)\n', 'link.py', 'exec'), link.__dict__)
    sys.modules['link'] = link

TMP = "/tmp/probv"
os.makedirs(TMP, exist_ok=True)


def image_path(wid):
    for d in ("test_images_01", "test_images_02"):
        p = os.path.join(DATA, d, f"{wid}.tif")
        if os.path.exists(p):
            return p


def post(job):
    """CPU worker: cached probability -> {variant: json}."""
    wid, prob_path = job
    try:
        prob = np.load(prob_path); os.remove(prob_path)
        rgb = None
        out = {}
        for v in VARIANTS:
            try:
                mask = prob >= int(round(v["thr"] * 255))
                if v["method"] == "host":
                    if rgb is None:
                        rgb = np.asarray(Image.open(image_path(wid)).convert("RGB"))
                    curves = host.curves_from_mask(mask, rgb, **v.get("kw", {}))
                else:
                    curves = link.mask_to_curves(mask, None, **v.get("kw", {}))
                cell = json.dumps(curves, separators=(",", ":"))
                metric._parse_curves(cell, metric.ParticipantVisibleError, f"id {wid}")   # official parser accepts it
            except Exception as e:           # a failed well is written as [] (scores 0, the file stays valid)
                print("FAILED", v["name"], wid, repr(e)[:200], flush=True); cell = "[]"
            out[v["name"]] = cell
        return wid, out
    except Exception as e:
        print("FAILED", wid, repr(e)[:200], flush=True)
        return wid, {v["name"]: "[]" for v in VARIANTS}


if __name__ == "__main__":
    pool = Pool(args.procs)                                   # before CUDA: a CUDA context does not survive fork
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = host.load_model(WEIGHTS, dev)                       # eval(): BatchNorm uses running statistics
    if dev == "cuda":
        net = net.half()
    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"), dtype={"id": str})
    ids = [i for i in sample.id if image_path(i)]
    ids.sort(key=lambda i: os.path.getsize(image_path(i)))   # small first: a time-out only drops the largest wells
    if args.limit:
        ids = ids[: args.limit]
    print(f"{len(ids)} test wells on {dev}, {len(VARIANTS)} variants", flush=True)
    res = {v["name"]: {} for v in VARIANTS}
    pending, t0 = [], time.time()

    @torch.no_grad()
    def prob_of(img):
        if dev == "cuda":
            # host.predict casts to float; run the half model through a thin wrapper
            class Half(torch.nn.Module):
                def __init__(s, m): super().__init__(); s.m = m
                def forward(s, x): return s.m(x.half()).float()
            return host.predict(Half(net), img, dev)
        return host.predict(net, img, dev)

    for n, wid in enumerate(ids, 1):
        if time.time() - t0 > args.time_budget:
            print(f"TIME BUDGET reached after {n - 1}/{len(ids)} wells; the rest stay []", flush=True); break
        try:
            img = np.asarray(Image.open(image_path(wid)).convert("RGB"))
            p = os.path.join(TMP, f"{wid}.npy"); np.save(p, prob_of(img)); del img
            pending.append(pool.apply_async(post, ((wid, p),)))
        except Exception as e:
            print("FAILED inference", wid, repr(e)[:200], flush=True)
        while len(pending) > 4 * args.procs:                  # keep /tmp and memory bounded
            wid_, out = pending.pop(0).get()
            for k, c in out.items(): res[k][wid_] = c
        if n % 50 == 0:
            print(f"{n}/{len(ids)} inferred, {time.time() - t0:.0f}s", flush=True)
    for r in pending:
        wid_, out = r.get()
        for k, c in out.items(): res[k][wid_] = c
    pool.close(); pool.join()
    for v in VARIANTS:
        sub = pd.DataFrame({"id": sample.id, "curves": [res[v["name"]].get(i, "[]") for i in sample.id]})
        path = os.path.join(args.out, f"{v['name']}.csv.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("submission.csv", sub.to_csv(index=False))
        print("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB;", (sub.curves != "[]").sum(), "wells with curves",
              f"{time.time() - t0:.0f}s", flush=True)
