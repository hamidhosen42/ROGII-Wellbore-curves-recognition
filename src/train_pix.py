"""Train the per-pixel LightGBM curve classifier on sampled candidate pixels inside the evaluation zone.

Usage: .venv/bin/python src/train_pix.py <wells.txt: "part id" per line> <out_model.txt> [n_per_class]
"""
import json, os, sys, time
from multiprocessing import Pool

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import pixfeat  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
N = int(sys.argv[3]) if len(sys.argv) > 3 else 20000


def zones_of(part, ids):
    df = pd.read_csv(os.path.join(ROOT, "data", f"train_curves_{part}.csv"), usecols=["id", "zone"], dtype={"id": str})
    df = df[df.id.isin(ids)]
    return {i: np.asarray(json.loads(z), float) for i, z in zip(df.id, df.zone)}


def sample_well(job):
    part, wid, zone, seed = job
    rng = np.random.default_rng(seed)
    rgb = np.array(Image.open(os.path.join(ROOT, "data", f"train_images_{part}", f"{wid}.tif")).convert("RGB"))
    lab = np.array(Image.open(os.path.join(ROOT, "data", f"train_masks_{part}", f"{wid}.png"))) > 0
    H = rgb.shape[0]
    valid = pixfeat.zone_mask(lab.shape, zone)
    Xs, ys = [], []
    cover_hit = cover_all = 0
    block, pad = 8000, 80
    nblk = (H + block - 1) // block
    for y0 in range(0, H, block):
        a, b = max(0, y0 - pad), min(H, y0 + block + pad)
        cand, X = pixfeat.features(np.ascontiguousarray(rgb[a:b]))
        inner = np.zeros(cand.shape, bool); inner[y0 - a:y0 - a + min(block, H - y0)] = True
        ok = (valid[a:b] & inner)[cand]
        y = lab[a:b][cand]
        m = lab[a:b] & valid[a:b] & inner
        cover_hit += int((m & cand).sum()); cover_all += int(m.sum())
        for cls in (True, False):
            idx = np.flatnonzero(ok & (y == cls))
            k = min(len(idx), N // nblk + 1)
            if k:
                pick = rng.choice(idx, k, replace=False)
                Xs.append(X[pick]); ys.append(np.full(k, cls, np.uint8))
    return wid, np.concatenate(Xs), np.concatenate(ys), cover_hit, cover_all


if __name__ == "__main__":
    lines = [l.split() for l in open(sys.argv[1]).read().strip().splitlines()]
    jobs = []
    for part in sorted({p for p, _ in lines}):
        ids = [i for p, i in lines if p == part]
        z = zones_of(part, ids)
        jobs += [(part, i, z[i], n) for n, i in enumerate(ids) if i in z]
    t = time.time()
    with Pool(min(6, os.cpu_count())) as pool:
        res = pool.map(sample_well, jobs)
    X = np.concatenate([r[1] for r in res]); y = np.concatenate([r[2] for r in res])
    hit = sum(r[3] for r in res); tot = sum(r[4] for r in res)
    print(f"sampled {len(y)} px from {len(res)} wells in {time.time() - t:.0f}s; positives {y.mean():.2f}; "
          f"candidate recall of annotated pixels in zone = {hit / max(1, tot):.4f}", flush=True)
    # hold out whole wells for early stopping
    wid_of = np.concatenate([np.full(len(r[2]), k) for k, r in enumerate(res)])
    va = wid_of % 5 == 0
    dtr = lgb.Dataset(X[~va], y[~va], feature_name=pixfeat.FEATURES)
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    params = dict(objective="binary", learning_rate=0.08, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=0)
    bst = lgb.train(params, dtr, 400, valid_sets=[dva], callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)])
    bst.save_model(sys.argv[2])
    p = bst.predict(X[va]); acc = ((p > 0.5) == y[va]).mean()
    imp = sorted(zip(bst.feature_importance("gain"), pixfeat.FEATURES), reverse=True)[:8]
    print(f"held-out wells pixel accuracy {acc:.4f}; best iter {bst.best_iteration}; top features {[f for _, f in imp]}")
