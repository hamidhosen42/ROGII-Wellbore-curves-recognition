"""Ceiling of perfect instance separation: trace every label of the label mask on its own (as one curve per window)."""
import json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image
sys.path[:0] = ["data", "src"]
import metric, link
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None

def run(a):
    wid, g, z = a
    L = np.array(Image.open(f"data/train_masks_b12/{wid}.png"))
    H = L.shape[0]; windows = []
    for y0 in range(0, H, link.WINDOW):
        lo, hi = max(0, y0 - link.MARGIN), min(H, y0 + link.WINDOW + link.MARGIN)
        w = L[lo:hi]; cur = []
        for v in np.unique(w[w > 0]):
            res = link.trace_window_tour(w == v, color=False)
            piece = []
            for parts, _ in res:
                for p in parts:
                    p = p.copy(); p[:, 0] += lo
                    idx = np.flatnonzero((p[:, 0] >= y0) & (p[:, 0] <= y0 + link.WINDOW))
                    for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                        if len(seg) < 2: continue
                        if piece: piece.append(None)
                        piece += [[int(round(c)), int(round(r))] for r, c in link._simplify(p[seg])]
            if len([q for q in piece if q]) >= 2: cur.append(piece)
        windows.append(cur)
    pred = link.pack(windows)
    gt = metric._parse_curves(g, ValueError, wid)
    pc = metric._parse_curves(json.dumps(pred), metric.ParticipantVisibleError, wid)
    return metric.score_well(gt, pc, metric._parse_zone(z), details=True, chunk=metric.WINDOW)

if __name__ == "__main__":
    ids = open("data/val40_ids.txt").read().split()
    sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    with Pool(6) as p:
        r = [x for x in p.map(run, [(i, sol.at[i, "curves"], sol.at[i, "zone"]) for i in ids]) if x]
    r = np.array(r); print(f"instance-oracle mean S = {r[:,0].mean():.4f}  pairs {r[:,1].mean():.2f} missed {r[:,2].mean():.2f} spurious {r[:,3].mean():.2f}")
