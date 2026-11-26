"""Cache the host model's probability maps (CPU) for local b12 wells: data/prob_host/<id>.png (uint8, lossless).

Usage: .venv/bin/python src/host_prob.py <ids.txt> [more ids files...]
"""
import os, sys, time

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import host  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
torch.set_num_threads(os.cpu_count())
OUT = os.path.join(ROOT, "data", "prob_host")
os.makedirs(OUT, exist_ok=True)

net = host.load_model(os.path.join(ROOT, "ref", "host_out", "unet.pt"))
ids = []
for f in sys.argv[1:]:
    ids += [i for i in open(f).read().split() if i not in ids]
t0 = time.time()
for n, wid in enumerate(ids, 1):
    dst = os.path.join(OUT, f"{wid}.png")
    if os.path.exists(dst):
        continue
    t = time.time()
    img = np.asarray(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
    prob = host.predict(net, img)
    Image.fromarray(prob).save(dst + ".tmp.png")
    os.replace(dst + ".tmp.png", dst)
    print(f"{n}/{len(ids)} {wid} {img.shape[0]}x{img.shape[1]} {time.time() - t:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
print("done", flush=True)
