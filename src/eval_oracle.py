"""Upper bound of the linking step: feed the annotated mask (a perfect segmentation) to link.mask_to_curves and
score with the official metric on the downloaded b12 wells.

Usage: .venv/bin/python src/eval_oracle.py [n_wells]
"""
import json, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import metric  # noqa: E402
import link    # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def mask_path(wid):
    for d in ("train_masks_b12", "train_masks_b12/train_masks_b12"):
        f = os.path.join(ROOT, "data", d, f"{wid}.png")
        if os.path.exists(f):
            return f


KW = json.loads(os.environ.get("LINK_KW", "{}"))
USE_RGB = os.environ.get("USE_RGB", "0") == "1"
PIX_MODEL = os.environ.get("PIX_MODEL")          # set: the mask comes from the LightGBM pixel model, not the label
PIX_THR = float(os.environ.get("PIX_THR", "0.5"))
_BST = None


def run(args):
    wid, gt_cell, zone_cell = args
    labels = np.array(Image.open(mask_path(wid)))      # values = annotated curve index + 1 (0 = background)
    mask = labels > 0
    kw = dict(KW)
    if kw.pop("oracle_k", False):
        kw["labels"] = labels
    rgb = None
    if USE_RGB:
        rgb = np.array(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
    t = time.time()
    if PIX_MODEL:
        global _BST
        import lightgbm as lgb, pixfeat
        if _BST is None:
            _BST = lgb.Booster(model_file=PIX_MODEL)
        img = rgb if rgb is not None else np.array(
            Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
        mask = pixfeat.predict_mask(lambda X: _BST.predict(X, num_threads=1), img, PIX_THR)
        if not USE_RGB:
            rgb = None
    pred = link.mask_to_curves(mask, rgb, **kw)
    dt = time.time() - t
    gt = metric._parse_curves(gt_cell, ValueError, wid)
    pc = metric._parse_curves(json.dumps(pred, separators=(",", ":")), metric.ParticipantVisibleError, wid)
    r = metric.score_well(gt, pc, metric._parse_zone(zone_cell), details=True, chunk=metric.WINDOW)
    global _NBYTES
    return wid, r, len(json.dumps(pred, separators=(',', ':'))), mask.shape[0], dt


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    ids = [i for i in open(os.path.join(ROOT, "data", os.environ.get("IDS", "val40_ids.txt"))).read().split()
           if mask_path(i) and (not (USE_RGB or PIX_MODEL) or os.path.exists(os.path.join(ROOT, "data", "train_images_b12", f"{i}.tif")))][:n]
    sol = pd.read_csv(os.path.join(ROOT, "data", "train_curves_b12.csv"), dtype={"id": str}).set_index("id")
    jobs = [(i, sol.at[i, "curves"], sol.at[i, "zone"]) for i in ids]
    with Pool(min(6, max(1, os.cpu_count() - 2))) as pool:
        res = pool.map(run, jobs)
    rows = [(w, *r, nc, h, dt) for w, r, nc, h, dt in res if r is not None]
    df = pd.DataFrame(rows, columns=["id", "S", "pairs", "missed", "spurious", "n_curves", "height", "sec"])
    pd.set_option("display.width", 200)
    print(df.sort_values("S").to_string(index=False, float_format="%.3f"))
    print(f"\nwells scored: {len(df)}  mean S = {df.S.mean():.4f}  "
          f"(mean per-window pairs {df.pairs.mean():.2f}, missed {df.missed.mean():.2f}, spurious {df.spurious.mean():.2f})")
