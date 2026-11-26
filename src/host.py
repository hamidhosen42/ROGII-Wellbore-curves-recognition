"""The host's public baseline (asimandia/rogii-baseline-unet-2gpu-local), copied for local experiments.

The model, tiling and curves_from_mask are the host's code; the only change is that the linking constants are keyword
arguments (defaults = the host's values) so that they can be swept on cached probability maps.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

TILE, OVERLAP, THRESHOLD = 1024, 32, 0.15
MIN_LINK, MIN_TRACK, MAX_CURVES = 20, 100, 300
GAP_MAX, COL_MAX = 1500, 110


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(s, ch=(16, 32, 64, 128, 192)):
        super().__init__()
        s.enc = nn.ModuleList([block(3, ch[0])] + [block(ch[k], ch[k + 1]) for k in range(len(ch) - 1)])
        s.dec = nn.ModuleList([block(ch[k + 1] + ch[k], ch[k]) for k in range(len(ch) - 1)])
        s.out = nn.Conv2d(ch[0], 1, 1)

    def forward(s, x):
        x = (x - 0.5) / 0.5; f = []
        for k, e in enumerate(s.enc):
            x = e(x if k == 0 else F.max_pool2d(x, 2)); f.append(x)
        x = f[-1]
        for k in range(len(s.dec) - 1, -1, -1):
            x = F.interpolate(x, size=f[k].shape[-2:], mode="bilinear", align_corners=False)
            x = s.dec[k](torch.cat([x, f[k]], 1))
        return s.out(x)


def load_model(path, device="cpu"):
    net = UNet()
    net.load_state_dict(torch.load(path, map_location=device))
    return net.to(device).eval()                      # eval: BatchNorm uses its running statistics


@torch.no_grad()
def predict(net, image, device="cpu", bs=4):
    """Curve probability 0..255 for every pixel of an (H, W, 3) uint8 image (host's tiling)."""
    H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    for b in range(0, len(tiles), bs):
        sel = tiles[b:b + bs]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
            crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
        t = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255
        p = (torch.sigmoid(net(t).float()) * 255).round().byte().cpu().numpy()[:, 0]
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]
            out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
    return out


def curves_from_mask(mask, image, min_link=MIN_LINK, min_track=MIN_TRACK, max_curves=MAX_CURVES,
                     gap_max=GAP_MAX, col_max=COL_MAX, dx_base=12.0, dx_slope=0.06, simplify=1.0):
    H, W = mask.shape; ys, xs = np.nonzero(skeletonize(mask))
    if len(ys) < min_link: return []
    key = ys.astype(np.int64) * W + xs; n = len(key); edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H); nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk); pos[pos >= n] = n - 1; hit = key[pos] == nk
        edges.append((np.flatnonzero(ok)[hit], pos[hit]))
    a = np.concatenate([e[0] for e in edges]); b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    nj = (deg[a] < 3) & (deg[b] < 3)
    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)), directed=False)
    order = np.argsort(chain, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)
    size = np.bincount(comp); parts = {}
    for g in groups:
        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < min_link: continue
        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), simplify)
        if len(pts) >= 2: parts.setdefault(int(comp[g[0]]), []).append(pts)
    comps = np.array(sorted(parts))
    if len(comps) == 0: return []
    root = {int(c): int(c) for c in comps}

    def find_root(x):
        while root[x] != x: root[x] = root[root[x]]; x = root[x]
        return x
    if len(comps) > 1 and gap_max > 0:
        o = np.argsort(comp, kind="stable"); sc = comp[o]; st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]]); en = np.r_[st[1:], n] - 1
        first = dict(zip(sc[st].tolist(), o[st].tolist())); last = dict(zip(sc[st].tolist(), o[en].tolist()))
        fi = np.array([first[int(c)] for c in comps]); la = np.array([last[int(c)] for c in comps])
        ty, tx, by, bx = ys[fi].astype(float), xs[fi].astype(float), ys[la].astype(float), xs[la].astype(float)
        colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1) for k in range(3)], 1)[comps]
        by_top = np.argsort(ty); tys = ty[by_top]; cand = []
        for i in range(len(comps)):
            js = by_top[np.searchsorted(tys, by[i] - 15):np.searchsorted(tys, by[i] + gap_max, side="right")]; js = js[js != i]
            if len(js) == 0: continue
            gap = np.maximum(ty[js] - by[i], 0); dx = np.abs(tx[js] - bx[i]); cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            m = (dx <= dx_base + dx_slope * gap) & (cd <= col_max)
            cand += [(d + 0.05 * g_ + 0.3 * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]
        cand.sort(); has_next, has_prev = set(), set()
        for _, i, j in cand:
            if i in has_next or j in has_prev: continue
            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))
            if ri == rj: continue
            root[ri] = rj; has_next.add(i); has_prev.add(j)
    tracks = {}
    for c in comps: tracks.setdefault(find_root(int(c)), []).append(int(c))
    items = sorted([(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= min_track], key=lambda t: -t[0])
    out = []
    for _, v in items[:max_curves]:
        cur, first_part = [], True
        for c in v:
            for p in parts[c]:
                if not first_part: cur.append(None)
                first_part = False; cur += np.rint(p).astype(int).tolist()
        out.append(cur)
    return out
