"""Host U-Net (weights from the host's public notebook) -> probability per test well on the GPUs -> colour_rows curves
+ learned LightGBM curve filter in a CPU pool -> submission.csv.zip. Every probability map is also kept (PNG, in
zip parts) so later grouping experiments can run on CPU only.

Local check (CPU):  python kaggle/crows_infer.py --data data --weights ref/host_out/unet.pt --limit 2
Kaggle: built by kaggle/build_crows.py (host.py, colour_rows.py, curve_feats.py and the filter model inlined).
"""
import argparse, glob, io, json, os, sys, threading, time, zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--weights", default=None)
ap.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle") else "work/crows_out")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--procs", type=int, default=min(4, os.cpu_count() or 1))
ap.add_argument("--time_budget", type=float, default=10.5 * 3600)
ap.add_argument("--thr", type=float, default=0.4)          # mask threshold on the probability
ap.add_argument("--keep", type=float, default=0.3)         # filter threshold (cross-validated on b12: 0.2-0.3)
ap.add_argument("--filter", default="work/crows_cache/v2/filter_all.txt")
ap.add_argument("--save_prob", type=int, default=1)
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
FILTER_TXT = None                                         # set by the build script (model text inlined)


def find(name, root="/kaggle/input"):
    for d, dirs, files in os.walk(root):
        if name in dirs or name in files:
            return os.path.join(d, name)


DATA = args.data or os.path.dirname(find("sample_submission.csv"))
WEIGHTS = args.weights or find("unet.pt")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [DATA, os.path.join(HERE, "..", "src")]
if not os.path.exists(os.path.join(DATA, "metric.py")) and find("metric.py"):
    sys.path.insert(0, os.path.dirname(find("metric.py")))
import metric  # noqa: E402
try:
    import host, colour_rows, curve_feats  # noqa: E401,E402
except ImportError:
    host = colour_rows = curve_feats = None
# <<INLINE>>
TMP = "/tmp/probc"
os.makedirs(TMP, exist_ok=True)
_BST = None


def image_path(wid):
    for d in ("test_images_01", "test_images_02"):
        p = os.path.join(DATA, d, f"{wid}.tif")
        if os.path.exists(p):
            return p


def post(job):
    """CPU worker: probability map -> filtered curves (JSON cell) and the map as PNG bytes"""
    global _BST
    wid, prob_path = job
    png = None
    try:
        import lightgbm as lgb
        if _BST is None:
            _BST = lgb.Booster(model_str=FILTER_TXT) if FILTER_TXT else lgb.Booster(model_file=args.filter)
        prob = np.load(prob_path); os.remove(prob_path)
        if args.save_prob:
            b = io.BytesIO(); Image.fromarray(prob).save(b, format="PNG", optimize=False, compress_level=6); png = b.getvalue()
        rgb = np.asarray(Image.open(image_path(wid)).convert("RGB"))
        curves = colour_rows.colour_row_curves(prob >= int(round(args.thr * 255)), rgb)
        if curves:
            keep = _BST.predict(curve_feats.feats(curves, prob, rgb)) >= args.keep
            curves = [c for c, k in zip(curves, keep) if k]
        cell = json.dumps(curves[:300], separators=(",", ":"))
        metric._parse_curves(cell, metric.ParticipantVisibleError, f"id {wid}")     # the official parser accepts it
        return wid, cell, png
    except Exception as e:                                # a failed well is written as [] (scores 0, file stays valid)
        print("FAILED", wid, repr(e)[:200], flush=True)
        return wid, "[]", png


if __name__ == "__main__":
    pool = Pool(args.procs)                               # before CUDA: a CUDA context does not survive fork
    import torch
    ngpu = torch.cuda.device_count()
    devs = [f"cuda:{i}" for i in range(ngpu)] or ["cpu"]
    nets = []
    for d in devs:
        n = host.load_model(WEIGHTS, d)
        nets.append(n.half() if d != "cpu" else n)

    class Half(torch.nn.Module):                          # host.predict feeds float; the model runs in half
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x): return s.m(x.half()).float()

    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"), dtype={"id": str})
    ids = [i for i in sample.id if image_path(i)]
    ids.sort(key=lambda i: os.path.getsize(image_path(i)))   # small first: a time-out only drops the largest wells
    if args.limit:
        ids = ids[: args.limit]
    print(f"{len(ids)} test wells on {devs}, thr {args.thr}, keep {args.keep}", flush=True)
    res, pending, t0, lock = {}, [], time.time(), threading.Lock()
    zips = [zipfile.ZipFile(os.path.join(args.out, f"prob_part{k}.zip"), "w", zipfile.ZIP_STORED) for k in range(4)]

    def collect(block):
        while len(pending) > (4 * args.procs if block else 0):
            wid_, r = pending.pop(0)
            try:
                _, cell, png = r.get(timeout=1800)      # a dead worker must not hang the run
            except Exception as e:
                print("FAILED post (timeout/worker)", wid_, repr(e)[:120], flush=True); cell, png = "[]", None
            res[wid_] = cell
            if png is not None:
                zips[hash(wid_) % 4].writestr(f"{wid_}.png", png)

    def gpu_worker(k):
        net = Half(nets[k]) if devs[k] != "cpu" else nets[k]
        for n in range(k, len(ids), len(devs)):
            wid = ids[n]
            if time.time() - t0 > args.time_budget:
                print(f"TIME BUDGET reached at well {n}; the rest stay []", flush=True); return
            try:
                img = np.asarray(Image.open(image_path(wid)).convert("RGB"))
                with torch.no_grad():
                    prob = host.predict(net, img, devs[k])
                p = os.path.join(TMP, f"{wid}.npy"); np.save(p, prob); del img, prob
                with lock:
                    pending.append((wid, pool.apply_async(post, ((wid, p),))))
                    collect(True)
            except Exception as e:
                print("FAILED inference", wid, repr(e)[:200], flush=True)
            if n % 50 == 0:
                print(f"{n}/{len(ids)} inferred, {time.time() - t0:.0f}s", flush=True)

    th = [threading.Thread(target=gpu_worker, args=(k,)) for k in range(len(devs))]
    [t.start() for t in th]; [t.join() for t in th]
    with lock:
        collect(False)
    pool.close(); pool.join()
    for z in zips:
        z.close()
    sub = pd.DataFrame({"id": sample.id, "curves": [res.get(i, "[]") for i in sample.id]})
    path = os.path.join(args.out, "submission.csv.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", sub.to_csv(index=False))
    print("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB;", (sub.curves != "[]").sum(), "wells with curves",
          f"{time.time() - t0:.0f}s", flush=True)
