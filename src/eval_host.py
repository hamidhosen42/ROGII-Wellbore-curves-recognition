"""Score linking variants on the cached host probability maps (data/prob_host/<id>.png) with the official metric.

Usage: CFG='{"method":"host","thr":0.15}' .venv/bin/python src/eval_host.py <ids.txt> [more ids files]
  method "host": host.curves_from_mask(prob >= thr*255, rgb, **kw)
  method "tour": link.mask_to_curves(prob >= thr*255, None, **kw)
  method "track": track.track_curves(prob >= thr*255, **kw)  (row-wise tracker, src/track.py)
Extra keys of CFG go to that function. Wells whose map is not cached yet are skipped (the count is printed).
"""
import json, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "data"), os.path.join(ROOT, "src")]
import metric, host, link, track, colour_link, mono, colour_rows  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CFG = json.loads(os.environ.get("CFG", '{"method":"host","thr":0.15}'))


def run(job):
    wid, gt_cell, zone_cell = job
    cfg = dict(CFG); method = cfg.pop("method"); thr = cfg.pop("thr")
    prob = np.asarray(Image.open(os.path.join(ROOT, "data", "prob_host", f"{wid}.png")))
    mask = prob >= int(round(thr * 255))
    t = time.time()
    if method == "host":
        rgb = np.asarray(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
        pred = host.curves_from_mask(mask, rgb, **cfg)
    elif method == "colour":
        rgb = np.asarray(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
        pred = colour_link.colour_curves(mask, rgb, **cfg)
    elif method == "crows":
        rgb = np.asarray(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
        pred = colour_rows.colour_row_curves(mask, rgb, **cfg)
    elif method == "mono":
        rgb = None
        if cfg.pop("rgb", True):
            rgb = np.asarray(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
        pred = mono.mono_curves(mask, rgb, **cfg)
    elif method == "track":
        pred = track.track_curves(mask, **cfg)
    else:
        rgb = None
        if cfg.pop("rgb", False):
            rgb = np.asarray(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
        pred = link.mask_to_curves(mask, rgb, **cfg)
    cell = json.dumps(pred, separators=(",", ":"))
    gt = metric._parse_curves(gt_cell, ValueError, wid)
    pc = metric._parse_curves(cell, metric.ParticipantVisibleError, wid)
    r = metric.score_well(gt, pc, metric._parse_zone(zone_cell), details=True, chunk=metric.WINDOW)
    return wid, r, len(pred), len(cell), time.time() - t


if __name__ == "__main__":
    ids = []
    for f in sys.argv[1:]:
        ids += [i for i in open(f).read().split() if i not in ids]
    have = [i for i in ids if os.path.exists(os.path.join(ROOT, "data", "prob_host", f"{i}.png"))]
    sol = pd.read_csv(os.path.join(ROOT, "data", "train_curves_b12.csv"), dtype={"id": str}).set_index("id")
    with Pool(int(os.environ.get("PROCS", min(6, os.cpu_count())))) as pool:
        res = pool.map(run, [(i, sol.at[i, "curves"], sol.at[i, "zone"]) for i in have])
    rows = [(w, *r, nc, nb, dt) for w, r, nc, nb, dt in res if r is not None]
    df = pd.DataFrame(rows, columns=["id", "S", "pairs", "missed", "spurious", "n_curves", "json_bytes", "sec"])
    out = os.environ.get("OUT")
    if out:
        df.to_csv(out, index=False)
    print(f"{json.dumps(CFG)} | wells {len(df)}/{len(ids)} | mean S = {df.S.mean():.4f} | pairs {df.pairs.mean():.2f} "
          f"missed {df.missed.mean():.2f} spurious {df.spurious.mean():.2f} | {df.json_bytes.mean() / 1e6:.2f} MB/well")
