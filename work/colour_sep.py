"""How separable are touching annotated curves by ink colour? (b12, GT masks + images)
For every well: median RGB of each label's pixels; for every pair of labels that come within 3 px of each other
somewhere, the Lab colour distance between them, and how many pixels they touch over."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
Image.MAX_IMAGE_PIXELS = None

def run(w):
    L = np.asarray(Image.open(f'data/train_masks_b12/{w}.png'))
    img = np.asarray(Image.open(f'data/train_images_b12/{w}.tif').convert('RGB'))
    ks = [k for k in np.unique(L) if k]
    lab = {}
    for k in ks:
        px = img[L == k]
        lab[k] = rgb2lab(np.median(px, 0)[None, None] / 255.0)[0, 0]
    out = []
    for i, a in enumerate(ks):
        da = ndi.binary_dilation(L == a, iterations=3)
        for b in ks[i + 1:]:
            t = int((da & (L == b)).sum())
            if t:
                out.append((w, a, b, t, float(np.linalg.norm(lab[a] - lab[b])), float(lab[a][0]), float(lab[b][0])))
    return out

if __name__ == '__main__':
    ids = open('data/val40_ids.txt').read().split()
    with Pool(6) as p:
        rows = sum(p.map(run, ids), [])
    df = pd.DataFrame(rows, columns=['id', 'a', 'b', 'touch_px', 'dE', 'La', 'Lb'])
    df.to_csv('work/colour_sep_val40.csv', index=False)
    print('touching pairs', len(df), 'in', df.id.nunique(), 'wells')
    for t in (10, 25, 40):
        print(f'  dE < {t}: {(df.dE < t).mean():.1%} of pairs, {df.touch_px[df.dE < t].sum() / df.touch_px.sum():.1%} of touching pixels')
    print('  median dE', round(df.dE.median(), 1))
