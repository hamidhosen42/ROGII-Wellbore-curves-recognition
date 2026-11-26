"""ROGII 2 - wellbore curve tracing: crops -> U-Net -> tiled inference -> link.mask_to_curves -> local score -> submission.

Stages (comma separated in --stages): prep, train, val, test.
On Kaggle the competition data is found under /kaggle/input; locally pass --data <folder> (same layout).
link.py is inlined into this file by kaggle/build.py when the Kaggle kernel is built.

Smoke test on CPU (local):  python kaggle/pipeline.py --data data --smoke --stages prep,train,val
"""
import argparse, glob, io, json, math, os, random, sys, time, zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# ----------------------------------------------------------------------------------------------- config
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None, help="competition data folder (default: found under /kaggle/input)")
ap.add_argument("--work", default="/kaggle/working" if os.path.exists("/kaggle") else "work/pipe")
ap.add_argument("--stages", default="prep,train,val,test")
ap.add_argument("--train_parts", default="b01,b02,b03,b04,b05,b06,b07,b08,b09,b10,b11")
ap.add_argument("--val_part", default="b12")
ap.add_argument("--crop", type=int, default=512)
ap.add_argument("--crops_per_well", type=int, default=6)
ap.add_argument("--encoder", default="resnet34")
ap.add_argument("--pretrained", default="imagenet", help="'imagenet' or 'none' (check the Rules page)")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--tile", type=int, default=1024)
ap.add_argument("--overlap", type=int, default=64)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--n_val", type=int, default=80, help="b12 wells scored locally")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--smoke", action="store_true", help="tiny run: few wells, few steps (CPU check)")
ap.add_argument("--wells", default=None, help="file with ids to use for prep (local smoke test)")
args, _ = ap.parse_known_args()

random.seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.work, exist_ok=True)


def find(name, root="/kaggle/input"):
    for d, dirs, files in os.walk(root):
        if name in dirs or name in files:
            return os.path.join(d, name)


DATA = args.data or os.path.dirname(find("sample_submission.csv"))
sys.path.insert(0, DATA)                     # metric.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import metric                                 # noqa: E402
try:
    import link                               # noqa: E402  (local); on Kaggle build.py inlines it below
except ImportError:
    link = None
# <<LINK_INLINE>>

CROPS = os.path.join(args.work, "crops")
MODEL = os.path.join(args.work, "unet.pt")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def image_path(part, wid):
    for d in (f"train_images_{part}", "test_images_01", "test_images_02"):
        p = os.path.join(DATA, d, f"{wid}.tif")
        if os.path.exists(p):
            return p


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def read_zones(part):
    """id -> zone array, without keeping the (large) curves column."""
    f = os.path.join(DATA, f"train_curves_{part}.csv")
    df = pd.read_csv(f, usecols=["id", "zone"], dtype={"id": str})
    return {i: np.asarray(json.loads(z), float) for i, z in zip(df.id, df.zone)}


# ----------------------------------------------------------------------------------------------- prep
def _prep_well(job):
    """Cut crops of one well: image as JPEG, target as PNG with 0 = background, 1 = curve, 255 = ignore (outside the
    evaluation zone: curves there exist but are not annotated)."""
    part, wid, zone, n, size, seed = job
    rng = np.random.default_rng(seed)
    try:
        rgb = load_rgb(image_path(part, wid))
        lab = np.array(Image.open(os.path.join(DATA, f"train_masks_{part}", f"{wid}.png")))
    except Exception as e:                                   # a broken file must not stop the run
        return wid, 0, str(e)
    H, W = lab.shape
    valid = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in zone:
        valid[max(0, int(y0)):int(math.ceil(y1)) + 1, max(0, int(x0)):int(math.ceil(x1)) + 1] = True
    ys, xs = np.nonzero(lab[::8, ::8] > 0)
    out = 0
    for k in range(n):
        if len(ys) and rng.random() < 0.8:                   # mostly centred on a curve pixel
            j = rng.integers(len(ys)); cy, cx = ys[j] * 8, xs[j] * 8
        else:
            z = zone[rng.integers(len(zone))]
            cy = rng.uniform(max(0, z[1]), min(H, z[3])); cx = rng.uniform(max(0, z[0]), min(W, z[2]))
        y0 = int(np.clip(cy - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, H - size)))
        x0 = int(np.clip(cx - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, W - size)))
        img = np.full((size, size, 3), 255, np.uint8); tgt = np.full((size, size), 255, np.uint8)
        a = rgb[y0:y0 + size, x0:x0 + size]; h, w = a.shape[:2]
        img[:h, :w] = a
        t = (lab[y0:y0 + size, x0:x0 + size] > 0).astype(np.uint8)
        t[~valid[y0:y0 + size, x0:x0 + size]] = 255
        tgt[:h, :w] = t
        Image.fromarray(img).save(os.path.join(CROPS, f"{wid}_{k}.jpg"), quality=95)
        Image.fromarray(tgt).save(os.path.join(CROPS, f"{wid}_{k}.png"))
        out += 1
    return wid, out, ""


def stage_prep():
    os.makedirs(CROPS, exist_ok=True)
    man = pd.read_csv(os.path.join(DATA, "train_manifest.csv"), dtype=str)
    parts = args.train_parts.split(",")
    if args.wells:
        keep = set(open(args.wells).read().split())
        man = man[man.id.isin(keep)]
        parts = sorted(man.part.unique())
    jobs = []
    for part in parts:
        if not os.path.exists(os.path.join(DATA, f"train_curves_{part}.csv")):
            log("skip part (no labels here):", part); continue
        zones = read_zones(part)
        ids = man[man.part == part].id.tolist()
        if args.smoke:
            ids = ids[:6]
        jobs += [(part, i, zones[i], args.crops_per_well, args.crop, args.seed + n) for n, i in enumerate(ids) if i in zones
                 and os.path.exists(os.path.join(DATA, f"train_masks_{part}", f"{i}.png"))]
    log(f"prep: {len(jobs)} wells")
    done = 0
    with Pool(args.workers) as pool:
        for wid, n, err in pool.imap_unordered(_prep_well, jobs, chunksize=1):
            done += 1
            if err:
                log("prep failed", wid, err)
            if done % 200 == 0:
                log(f"prep {done}/{len(jobs)}")
    log("prep done:", len(glob.glob(os.path.join(CROPS, "*.png"))), "crops")


# ----------------------------------------------------------------------------------------------- model
def make_model(pretrained):
    import segmentation_models_pytorch as smp
    return smp.Unet(args.encoder, encoder_weights=None if pretrained in (None, "none") else pretrained,
                    in_channels=3, classes=1)


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


class CropDS:
    """Crops written by stage_prep (module level so that DataLoader workers can pickle it under spawn)."""

    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        import torch
        img = np.asarray(Image.open(self.names[i] + ".jpg"), np.float32)
        tgt = np.asarray(Image.open(self.names[i] + ".png"), np.uint8).copy()
        if random.random() < 0.5:                       # mirror: curve geometry is symmetric left/right
            img = img[:, ::-1]; tgt = tgt[:, ::-1]
        # scanner variation: brightness / contrast only (hue carries the curve identity)
        img = (img - 128) * random.uniform(0.8, 1.2) + 128 + random.uniform(-20, 20)
        img = (np.clip(img, 0, 255) - MEAN) / STD
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(tgt)))


def stage_train():
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = sorted(p[:-4] for p in glob.glob(os.path.join(CROPS, "*.png")))
    log(f"train: {len(names)} crops on {dev}")

    dl = DataLoader(CropDS(names), batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                    pin_memory=dev == "cuda", persistent_workers=args.workers > 0)
    model = make_model(args.pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epochs = 1 if args.smoke else args.epochs
    steps = len(dl) * epochs if not args.smoke else min(len(dl), 5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    step = 0
    for ep in range(epochs):
        model.train(); tot = 0.0; n = 0
        for x, y in dl:
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logit = model(x)[:, 0]
            logit = logit.float()
            valid = (y != 255).float(); t = (y == 1).float()
            bce = (F.binary_cross_entropy_with_logits(logit, t, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
            p = torch.sigmoid(logit) * valid
            dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)
            loss = bce + dice
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1; step += 1
            if step >= steps:
                break
        log(f"epoch {ep + 1}/{epochs} loss {tot / max(1, n):.4f}")
        torch.save(model.state_dict(), MODEL)
    log("saved", MODEL)


# ----------------------------------------------------------------------------------------------- inference
def predict_mask(model, rgb, dev):
    """Tiled inference over the whole scan; returns a bool mask (H, W). Every tile keeps only its centre."""
    import torch
    H, W = rgb.shape[:2]
    T, O = args.tile, args.overlap
    step = T - 2 * O
    out = np.zeros((H, W), bool)
    tiles = [(y, x) for y in range(-O, H, step) for x in range(-O, W, step)]
    if W <= T - 2 * O:
        tiles = [(y, -O) for y in range(-O, H, step)]
    bs = 4
    for i in range(0, len(tiles), bs):
        batch, pos = [], []
        for y, x in tiles[i:i + bs]:
            a = np.full((T, T, 3), 255, np.uint8)
            ys, xs = max(0, y), max(0, x)
            src = rgb[ys:y + T, xs:x + T]
            a[ys - y:ys - y + src.shape[0], xs - x:xs - x + src.shape[1]] = src
            batch.append(((a.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)); pos.append((y, x))
        xb = torch.from_numpy(np.stack(batch)).to(dev)
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            prob = torch.sigmoid(model(xb)[:, 0].float()).cpu().numpy()
        for (y, x), p in zip(pos, prob):
            y0, y1 = max(y + O, 0), min(y + T - O, H); x0, x1 = max(x + O, 0), min(x + T - O, W)
            if y1 > y0 and x1 > x0:
                out[y0:y1, x0:x1] = p[y0 - y:y1 - y, x0 - x:x1 - x] > args.thr
    return out


def _link_job(job):
    wid, packed, shape = job
    mask = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape).astype(bool)
    try:
        return wid, link.mask_to_curves(mask, None, dup=2)
    except Exception as e:                                   # a failed well is written as [] (scores 0, not an error)
        print("link failed", wid, e, flush=True)
        return wid, []


def run_inference(ids, part):
    """GPU in the main process, linking in a worker pool started BEFORE CUDA is touched (a CUDA context does not
    survive fork)."""
    pool = Pool(args.workers)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(None).to(dev)
    model.load_state_dict(torch.load(MODEL, map_location=dev))
    model.eval()                                            # BatchNorm must use running statistics
    pending, results = [], {}
    t0 = time.time()
    for n, wid in enumerate(ids):
        try:
            rgb = load_rgb(image_path(part, wid))
            m = predict_mask(model, rgb, dev)
            pending.append(pool.apply_async(_link_job, ((wid, np.packbits(m), m.shape),)))
        except Exception as e:
            log("inference failed", wid, e); results[wid] = []
        if (n + 1) % 25 == 0:
            log(f"inferred {n + 1}/{len(ids)}  {time.time() - t0:.0f}s")
    for r in pending:
        wid, curves = r.get()
        results[wid] = curves
    pool.close(); pool.join()
    return results


def to_frame(ids, results):
    return pd.DataFrame({"id": ids, "curves": [json.dumps(results.get(i, []), separators=(",", ":")) for i in ids]})


def stage_val():
    man = pd.read_csv(os.path.join(DATA, "train_manifest.csv"), dtype=str)
    ids = man[man.part == args.val_part].id.tolist()
    ids = [i for i in ids if image_path(args.val_part, i)]
    random.Random(0).shuffle(ids)
    ids = ids[: (3 if args.smoke else args.n_val)]
    log(f"val: {len(ids)} wells of {args.val_part}")
    sub = to_frame(ids, run_inference(ids, args.val_part))
    sol = pd.read_csv(os.path.join(DATA, f"train_curves_{args.val_part}.csv"), dtype={"id": str})
    sol = sol[sol.id.isin(ids)].copy(); sol["Usage"] = "Public"
    per = metric.score_per_well(sol, sub, "id", details=True)
    rows = [(w, *v) for w, v in per.items() if v is not None]
    df = pd.DataFrame(rows, columns=["id", "S", "pairs", "missed", "spurious"])
    df.to_csv(os.path.join(args.work, "val_per_well.csv"), index=False)
    log(f"LOCAL VAL ({len(df)} wells of {args.val_part}): mean S = {df.S.mean():.4f}  "
        f"pairs {df.pairs.mean():.2f} missed {df.missed.mean():.2f} spurious {df.spurious.mean():.2f}")


def stage_test():
    sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"), dtype={"id": str})
    ids = sample.id.tolist()
    if args.smoke:
        ids = [i for i in ids if image_path("", i)][:2]
    res = run_inference([i for i in ids if image_path("", i)], "")
    sub = to_frame(sample.id.tolist(), res)                 # every id once; missing wells are []
    for i, c in zip(sub.id, sub.curves):                    # the official parser must accept every row
        metric._parse_curves(c, metric.ParticipantVisibleError, f"id {i}")
    path = os.path.join(args.work, "submission.csv.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", sub.to_csv(index=False))
    log("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB,", (sub.curves != "[]").sum(), "wells with curves")


if __name__ == "__main__":
    for s in args.stages.split(","):
        log("=== stage", s)
        {"prep": stage_prep, "train": stage_train, "val": stage_val, "test": stage_test}[s]()
