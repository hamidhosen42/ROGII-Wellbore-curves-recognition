"""CPU only: probability maps saved by hosen42/rogii2-crows (prob_part*.zip) -> colour_rows curves + LightGBM filter
for several variants -> one submission zip per variant. colour_rows runs once per mask threshold.

Variants: [{"name": ..., "thr": mask threshold, "keep": filter threshold, "filter": model key}, ...]
Kaggle: built by kaggle/build_crows_variants.py (colour_rows.py, curve_feats.py and the filter models inlined).
"""
import argparse, glob, io, json, os, sys, time, zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--probs", default=None)                  # folder holding prob_part*.zip
ap.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "work/crows_var")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--time_budget", type=float, default=11.0 * 3600)
ap.add_argument("--variants", default=None)
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
VARIANTS = json.loads(args.variants) if args.variants else [{"name": "k20", "thr": 0.4, "keep": 0.2, "filter": "t40"}]
FILTERS = {}                                              # model key -> model text (set by the build script)
FILTER_FILES = {"t40": "work/crows_cache/v2/filter_all.txt"}


def find(name, root="/kaggle/input"):
    for d, dirs, files in os.walk(root):
        if name in dirs or name in files:
            return os.path.join(d, name)


DATA = args.data or os.path.dirname(find("sample_submission.csv"))
PROBS = args.probs or os.path.dirname(find("prob_part0.zip"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [DATA, os.path.join(HERE, "..", "src")]
if not os.path.exists(os.path.join(DATA, "metric.py")) and find("metric.py"):
    sys.path.insert(0, os.path.dirname(find("metric.py")))
import metric  # noqa: E402
try:
    import colour_rows, curve_feats  # noqa: E401,E402
except ImportError:
    colour_rows = curve_feats = None
# <<INLINE>>
_Z, _B = None, {}


def image_path(wid):
    for d in ("test_images_01", "test_images_02"):
        p = os.path.join(DATA, d, f"{wid}.tif")
        if os.path.exists(p):
            return p


def _zips():
    global _Z
    if _Z is None:
        _Z = {}
        for f in sorted(glob.glob(os.path.join(PROBS, "prob_part*.zip"))):
            z = zipfile.ZipFile(f)
            for n in z.namelist():
                _Z[n[:-4]] = z
    return _Z


def _booster(key):
    import lightgbm as lgb
    if key not in _B:
        _B[key] = lgb.Booster(model_str=FILTERS[key]) if key in FILTERS else lgb.Booster(model_file=FILTER_FILES[key])
    return _B[key]


def post(wid):
    out = {v["name"]: "[]" for v in VARIANTS}
    try:
        z = _zips().get(wid)
        if z is None:
            return wid, out
        prob = np.asarray(Image.open(io.BytesIO(z.read(f"{wid}.png"))))
        rgb = np.asarray(Image.open(image_path(wid)).convert("RGB"))
        for thr, kws in sorted({(v["thr"], json.dumps(v.get("kw", {}), sort_keys=True)) for v in VARIANTS}):
            kw = json.loads(kws); r = kw.pop("ridge", None)
            if r:
                kw["extra"] = colour_rows.ridge(prob, int(r))       # skeleton | prob ridge (v7)
            curves = colour_rows.colour_row_curves(prob >= int(round(thr * 255)), rgb, **kw)
            score = {}
            for v in VARIANTS:
                if v["thr"] != thr or json.dumps(v.get("kw", {}), sort_keys=True) != kws:
                    continue
                try:
                    if curves and v["filter"] not in score:
                        score[v["filter"]] = _booster(v["filter"]).predict(curve_feats.feats(curves, prob, rgb))
                    keep = [c for c, s in zip(curves, score.get(v["filter"], [])) if s >= v["keep"]]
                    cell = json.dumps(keep[:300], separators=(",", ":"))
                    metric._parse_curves(cell, metric.ParticipantVisibleError, f"id {wid}")
                    out[v["name"]] = cell
                except Exception as e:
                    print("FAILED", v["name"], wid, repr(e)[:150], flush=True)
    except Exception as e:
        print("FAILED", wid, repr(e)[:150], flush=True)
    return wid, out


if __name__ == "__main__":
    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"), dtype={"id": str})
    ids = [i for i in sample.id if image_path(i)]
    ids.sort(key=lambda i: os.path.getsize(image_path(i)))
    if args.limit:
        ids = ids[: args.limit]
    n_maps = sum(len(zipfile.ZipFile(f).namelist()) for f in glob.glob(os.path.join(PROBS, "prob_part*.zip")))
    # the parent must not open the zips it keeps: forked workers would share one file offset (BadZipFile errors)
    print(f"{len(ids)} wells, {n_maps} probability maps, {len(VARIANTS)} variants, {args.procs} procs", flush=True)
    res = {v["name"]: {} for v in VARIANTS}
    t0 = time.time()
    with Pool(args.procs) as pool:
        for n, (wid, out) in enumerate(pool.imap_unordered(post, ids, chunksize=2), 1):
            for k, c in out.items():
                res[k][wid] = c
            if n % 100 == 0:
                print(f"{n}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > args.time_budget:
                print("TIME BUDGET reached", flush=True); pool.terminate(); break
    for v in VARIANTS:
        sub = pd.DataFrame({"id": sample.id, "curves": [res[v["name"]].get(i, "[]") for i in sample.id]})
        path = os.path.join(args.out, f"{v['name']}.csv.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zz:
            zz.writestr("submission.csv", sub.to_csv(index=False))
        print("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB;", (sub.curves != "[]").sum(), "wells with curves",
              f"{time.time() - t0:.0f}s", flush=True)
