"""Where is the score lost: the model's mask, or the grouping of its pixels into curves?

For every b12 well with a cached host probability map (data/prob_host/<id>.png) this scores, with the official metric:
  tour   : link.mask_to_curves(prob >= thr)                      (what we submit)
  moracle: the model's mask, but every pixel gets the label of the nearest annotated curve (<= R px); each label is
           traced on its own. Perfect grouping on top of the model's mask: the gap tour -> moracle is the linking loss.
  goracle: the same per-label tracing on the annotated mask itself (perfect mask + perfect grouping).
  The gap moracle -> goracle is what a better segmentation model can still win.
Also per (curve, 1600-row window): the share of annotated pixels the model's mask covers (recall of the mask).

Usage: THR=0.4 R=3 .venv/bin/python src/eval_maskoracle.py data/val40_ids.txt [more id files]
"""
import json, os, sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "data"), os.path.join(ROOT, "src")]
import metric, link  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
THR = float(os.environ.get("THR", "0.4"))
R = float(os.environ.get("R", "3"))
KW = json.loads(os.environ.get("KW", '{"dup":0,"min_pix":10,"join_r":10,"group_min_pix":800}'))
KW_LABEL = {k: v for k, v in KW.items() if k != "group_min_pix"}      # one label = one curve: no size filter
CH = 4000                                                            # rows per chunk for the distance transform


def nearest_label(mask, labels):
    """label of the nearest annotated pixel (<= R px) for every mask pixel, 0 when none is that close"""
    out = np.zeros(labels.shape, labels.dtype)
    H, pad = labels.shape[0], int(np.ceil(R)) + 1
    for y0 in range(0, H, CH):
        a, b = max(0, y0 - pad), min(H, y0 + CH + pad)
        d, (iy, ix) = ndi.distance_transform_edt(labels[a:b] == 0, return_indices=True)
        lab = labels[a:b][iy, ix]
        lab[(d > R) | ~mask[a:b]] = 0
        out[y0:min(H, y0 + CH)] = lab[y0 - a:y0 - a + min(CH, H - y0)]
    return out


def per_label(lab):
    curves = []
    for k in np.unique(lab):
        if k == 0:
            continue
        m = lab == k
        if m.sum() < 10:
            continue
        pieces = sorted(link.mask_to_curves(m, None, **KW_LABEL), key=lambda c: min(p[1] for p in c if p is not None))
        one = []                                      # one label = one curve: its pieces joined with gaps (None)
        for c in pieces:
            if one:
                one.append(None)
            one += c
        if one:
            curves.append(one)
    return curves


def score(gt, pred, zone, wid):
    pc = metric._parse_curves(json.dumps(pred, separators=(",", ":")), metric.ParticipantVisibleError, wid)
    return metric.score_well(gt, pc, zone, details=True, chunk=metric.WINDOW)


def run(job):
    wid, gt_cell, zone_cell = job
    prob = np.asarray(Image.open(os.path.join(ROOT, "data", "prob_host", f"{wid}.png")))
    labels = np.asarray(Image.open(os.path.join(ROOT, "data", "train_masks_b12", f"{wid}.png")))
    mask = prob >= int(round(THR * 255))
    gt, zone = metric._parse_curves(gt_cell, ValueError, wid), metric._parse_zone(zone_cell)
    r_tour = score(gt, link.mask_to_curves(mask, None, **KW), zone, wid)
    lab_pred = nearest_label(mask, labels)
    r_mor = score(gt, per_label(lab_pred), zone, wid)
    r_gor = score(gt, per_label(labels), zone, wid)
    # mask recall per (curve, window): share of annotated pixels with a mask pixel within R
    near = ndi.distance_transform_edt(~mask) <= R if mask.any() else np.zeros_like(mask)
    rec = []
    for y0 in range(0, labels.shape[0], metric.WINDOW):
        L = labels[y0:y0 + metric.WINDOW]; N = near[y0:y0 + metric.WINDOW]
        ks, cnt = np.unique(L[L > 0], return_counts=True)
        hit = np.bincount(L[(L > 0) & N], minlength=int(L.max()) + 1) if (L > 0).any() else None
        for k, c in zip(ks, cnt):
            if c >= 50:
                rec.append((wid, y0, int(k), int(c), hit[k] / c))
    return (wid, r_tour, r_mor, r_gor), rec


if __name__ == "__main__":
    ids = []
    for f in sys.argv[1:]:
        ids += [i for i in open(f).read().split() if i not in ids]
    ids = [i for i in ids if os.path.exists(os.path.join(ROOT, "data", "prob_host", f"{i}.png"))]
    sol = pd.read_csv(os.path.join(ROOT, "data", "train_curves_b12.csv"), dtype={"id": str}).set_index("id")
    with Pool(int(os.environ.get("PROCS", 6))) as pool:
        res = pool.map(run, [(i, sol.at[i, "curves"], sol.at[i, "zone"]) for i in ids])
    rows, recs = [], []
    for (wid, a, b, c), rec in res:
        if a is None:
            continue
        rows.append((wid, *a, *b, *c)); recs += rec
    cols = ["id"] + [f"{p}_{q}" for p in ("tour", "mor", "gor") for q in ("S", "pairs", "missed", "spurious")]
    df = pd.DataFrame(rows, columns=cols)
    rc = pd.DataFrame(recs, columns=["id", "y0", "label", "pixels", "recall"])
    out = os.environ.get("OUT")
    if out:
        df.to_csv(out, index=False); rc.to_csv(out.replace(".csv", "_recall.csv"), index=False)
    print(f"THR {THR} R {R} wells {len(df)}")
    for p in ("tour", "mor", "gor"):
        print(f"  {p:5s} S {df[p + '_S'].mean():.4f}  pairs {df[p + '_pairs'].mean():.2f}  missed {df[p + '_missed'].mean():.2f}  "
              f"spurious {df[p + '_spurious'].mean():.2f}")
    print("  mask recall per (curve, window): " + "  ".join(
        f"<{t:.1f}: {(rc.recall < t).mean():.1%}" for t in (0.2, 0.5, 0.8)) + f"  median {rc.recall.median():.2f}  n {len(rc)}")
