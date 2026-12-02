"""Why are annotated curves missed by colour_rows? For every (GT label, 1600-row window) with >= 200 annotated
pixels: the predicted curve that covers most of its pixels (within 3 px) and that curve's dominant label.
  none      : no predicted curve covers >= 30 % of it
  merged    : the best curve belongs mostly to another label
  fragment  : the best curve is its own but covers < 70 % of the label's rows in the window
  ok        : covered >= 70 % by one curve of its own"""
import sys, pickle, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None

def run(f):
    w, c, X, y = pickle.load(open(f, 'rb'))
    L = np.asarray(Image.open(f'data/train_masks_b12/{w}.png'))
    H, W = L.shape
    import cv2
    own = np.zeros(L.shape, np.float32)                     # predicted curve id (+1), polylines drawn 1 px
    for k, cv in enumerate(c):
        part = []
        for q in cv + [None]:
            if q is None:
                if len(part) > 1:
                    cv2.polylines(own, [np.array(part, np.int32)], False, float(k + 1), 1)
                part = []
            else:
                part.append(q)
    own = own.astype(np.int32)
    dom = {}
    for k in range(len(c)):
        l = L[own == k + 1]; dom[k + 1] = np.bincount(l[l > 0]).argmax() if (l > 0).any() else 0
    d, (iy, ix) = ndi.distance_transform_edt(own == 0, return_indices=True)
    near = np.where(d <= 3, own[iy, ix], 0)
    out = []
    for y0 in range(0, H, 1600):
        Lw, Nw = L[y0:y0 + 1600], near[y0:y0 + 1600]
        for lab in np.unique(Lw[Lw > 0]):
            sel = Lw == lab
            if sel.sum() < 200:
                continue
            ids, cnt = np.unique(Nw[sel], return_counts=True)
            cnt = cnt[ids > 0]; ids = ids[ids > 0]
            if len(ids) == 0 or cnt.max() < 0.3 * sel.sum():
                out.append((w, y0, int(lab), 'none')); continue
            best = ids[cnt.argmax()]; share = cnt.max() / sel.sum()
            if dom.get(best) != lab:
                out.append((w, y0, int(lab), 'merged', int(dom.get(best))))
            elif share < 0.7:
                out.append((w, y0, int(lab), 'fragment'))
            else:
                out.append((w, y0, int(lab), 'ok'))
    return out

if __name__ == '__main__':
    for s in ('hold40',):
        ids = open(f'data/{s}_ids.txt').read().split()
        with Pool(6) as p:
            r = sum(p.map(run, [f'work/crows_cache/v2/{i}.pkl' for i in ids]), [])
        df = pd.DataFrame([x[:4] for x in r], columns=['id', 'y0', 'label', 'kind'])
        df['other'] = [x[4] if len(x) > 4 else 0 for x in r]
        df.to_csv(f'work/miss_{s}.csv', index=False)
        print(s, df.kind.value_counts(normalize=True).round(3).to_dict())
        print(df[df.kind == 'merged'].groupby('id').size().sort_values(ascending=False).head(6).to_dict())
