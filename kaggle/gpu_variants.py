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
args, _ = ap.parse_known_args()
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
# <<INLINE>>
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
