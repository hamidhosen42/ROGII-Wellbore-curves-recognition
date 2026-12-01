"""colour_rows output scored as is, and with an oracle filter (keep only curves whose points lie on annotated pixels,
one curve per annotated label per 1600-row window: the longest). Upper bound for a learned curve filter."""
import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None
sys.path[:0] = ['src', 'data']
import colour_rows, metric, link

def run(w):
    sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}).set_index('id')
    p = np.asarray(Image.open(f'data/prob_host/{w}.png')); m = p >= 102
    rgb = np.asarray(Image.open(f'data/train_images_b12/{w}.tif').convert('RGB'))
    L = np.asarray(Image.open(f'data/train_masks_b12/{w}.png'))
    d, (iy, ix) = ndi.distance_transform_edt(L == 0, return_indices=True)
    lab = np.where(d <= 3, L[iy, ix], 0)
    gt = metric._parse_curves(sol.at[w, 'curves'], ValueError, w); z = metric._parse_zone(sol.at[w, 'zone'])
    sc = lambda c: metric.score_well(gt, metric._parse_curves(json.dumps(c), metric.ParticipantVisibleError, w), z, details=True, chunk=metric.WINDOW)
    c = colour_rows.colour_row_curves(m, rgb)
    keep = []
    info = []
    for cv in c:
        P = np.array([q for q in cv if q is not None]).astype(int)
        l = lab[P[:, 1], np.clip(P[:, 0], 0, L.shape[1] - 1)]
        on = (l > 0).mean()
        dom = np.bincount(l[l > 0]).argmax() if (l > 0).any() else 0
        info.append((on, dom, P[:, 1].min(), P[:, 1].max(), len(P)))
    best = {}
    for i, (on, dom, y0, y1, n) in enumerate(info):
        if on < 0.5:
            continue
        for wdw in range(y0 // 1600, y1 // 1600 + 1):
            k = (dom, wdw)
            if k not in best or info[best[k]][4] < n:
                best[k] = i
    keep_idx = sorted(set(best.values()))
    tour = link.mask_to_curves(m, None, dup=0, min_pix=10, join_r=10, group_min_pix=1200)
    return w, sc(tour), sc(c), sc([c[i] for i in keep_idx])

if __name__ == '__main__':
    ids = open(sys.argv[1]).read().split()
    with Pool(6) as pool:
        res = [r for r in pool.map(run, ids) if r[1] is not None]
    for k, name in ((1, 'tour'), (2, 'crows'), (3, 'crows+oracle filter')):
        a = np.array([r[k] for r in res])
        print(f'{name:22s} S {a[:,0].mean():.4f} pairs {a[:,1].mean():.2f} missed {a[:,2].mean():.2f} spurious {a[:,3].mean():.2f}')
