"""CPU-only inference: LightGBM pixel model -> mask -> link.mask_to_curves -> submission.csv.zip.

Local:   python kaggle/cpu_infer.py --data data --model work/pix_trn45.txt --limit 2
Kaggle:  built by kaggle/build_cpu.py (pixfeat.py, link.py and the model text are inlined).
"""
import argparse, json, os, sys, time, zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--model", default=None)
ap.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "work/cpu")
ap.add_argument("--workers", type=int, default=os.cpu_count())
ap.add_argument("--limit", type=int, default=0, help="only the first N test wells (local check)")
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--link_kw", default='{"dup":2,"min_pix":10,"join_r":6,"group_min_pix":400}')
ap.add_argument("--time_budget", type=float, default=10.5 * 3600,
                help="seconds; after this the wells done so far are written and the rest stay [] (Kaggle stops at 12 h)")
ap.add_argument("--variants", default=None, help='JSON list of {"name","thr","link_kw"}: one zip per variant, one pass')
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)


def find(name, root="/kaggle/input"):
    for d, dirs, files in os.walk(root):
        if name in dirs or name in files:
            return os.path.join(d, name)


DATA = args.data or os.path.dirname(find("sample_submission.csv"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [DATA, os.path.join(HERE, "..", "src")]
import metric  # noqa: E402
try:
    import link, pixfeat  # noqa: E401,E402
except ImportError:
    link = pixfeat = None
MODEL_TEXT = None
# <<INLINE>>
LINK_KW = json.loads(args.link_kw)
VARIANTS = json.loads(args.variants) if args.variants else [{"name": "submission", "thr": args.thr, "link_kw": LINK_KW}]
_BST = None


def booster():
    global _BST
    if _BST is None:
        import lightgbm as lgb
        _BST = lgb.Booster(model_str=MODEL_TEXT) if MODEL_TEXT else lgb.Booster(model_file=args.model)
    return _BST


def image_path(wid):
    for d in ("test_images_01", "test_images_02"):
        p = os.path.join(DATA, d, f"{wid}.tif")
        if os.path.exists(p):
            return p


def run_well(wid):
    """Returns (wid, {variant name: json cell}, seconds, error)."""
    t = time.time()
    try:
        rgb = np.array(Image.open(image_path(wid)).convert("RGB"))
        bst = booster()
        prob = pixfeat.predict_prob(lambda X: bst.predict(X, num_threads=1), rgb)
        del rgb
        cells = {}
        for v in VARIANTS:
            try:
                curves = link.mask_to_curves(prob > v["thr"] * 255, None, **v["link_kw"])
                cell = json.dumps(curves, separators=(",", ":"))
                metric._parse_curves(cell, metric.ParticipantVisibleError, f"id {wid}")   # official parser accepts it
            except Exception as e:           # a failed well is written as [] (scores 0, not a rejected file)
                print("FAILED", v["name"], wid, repr(e), flush=True)
                cell = "[]"
            cells[v["name"]] = cell
        return wid, cells, time.time() - t, ""
    except Exception as e:
        return wid, {v["name"]: "[]" for v in VARIANTS}, time.time() - t, repr(e)


if __name__ == "__main__":
    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"), dtype={"id": str})
    ids = [i for i in sample.id if image_path(i)]
    # every well weighs the same in the score: do the small scans first, so a time-out only drops the largest ones
    ids.sort(key=lambda i: os.path.getsize(image_path(i)))
    if args.limit:
        ids = ids[: args.limit]
    print(f"{len(ids)} test wells, {args.workers} workers", flush=True)
    res, t0 = {v["name"]: {} for v in VARIANTS}, time.time()
    pool = Pool(args.workers)
    try:
        for n, (wid, cells, dt, err) in enumerate(pool.imap_unordered(run_well, ids), 1):
            for k, c in cells.items():
                res[k][wid] = c
            if err:
                print("FAILED", wid, err, flush=True)
            if n % 25 == 0 or n == len(ids):
                print(f"{n}/{len(ids)} done, {time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > args.time_budget:
                print(f"TIME BUDGET reached after {n}/{len(ids)} wells: writing what is done, the rest stay []", flush=True)
                break
    finally:
        pool.terminate()
    for v in VARIANTS:
        sub = pd.DataFrame({"id": sample.id, "curves": [res[v["name"]].get(i, "[]") for i in sample.id]})
        path = os.path.join(args.out, f"{v['name']}.csv.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("submission.csv", sub.to_csv(index=False))
        print("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB;", (sub.curves != "[]").sum(), "wells with curves",
              flush=True)
