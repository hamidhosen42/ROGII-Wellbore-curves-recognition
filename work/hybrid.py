"""Hybrid of tour linking and filtered colour_rows curves, scored on val40 / hold40 with cross-fitted filters.
A tour curve that holds >= MIN_K accepted colour_rows curves (each lies >= COVER inside the tour curve's 5-px band)
is replaced by them; other tour curves stay. EXTRA=1 also adds accepted colour_rows curves no tour curve holds.
usage: THR=0.3 MIN_K=2 COVER=0.6 EXTRA=0 python work/hybrid.py"""
import os, sys, json, pickle, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
sys.path[:0] = ['src', 'data']
import metric, link
import lightgbm as lgb

THR = float(os.environ.get('THR', 0.3)); MIN_K = int(os.environ.get('MIN_K', 2))
COVER = float(os.environ.get('COVER', 0.6)); EXTRA = os.environ.get('EXTRA', '0') == '1'
TAG = os.environ.get('TAG', 'v2')


def draw(shape, cv, val=1, th=1):
    img = np.zeros(shape, np.uint8); part = []
    for q in cv + [None]:
        if q is None:
            if len(part) > 1:
                cv2.polylines(img, [np.array(part, np.int32)], False, val, th)
            part = []
        else:
            part.append(q)
    return img


def run(args):
    w, model = args
    w_, c, X, y = pickle.load(open(f'work/crows_cache/{TAG}/{w}.pkl', 'rb'))
    bst = lgb.Booster(model_file=model)
    keep = bst.predict(X) >= THR if len(c) else np.zeros(0, bool)
    K = [cv for cv, k in zip(c, keep) if k]
    p = np.asarray(Image.open(f'data/prob_host/{w}.png')); m = p >= 102
    T = link.mask_to_curves(m, None, dup=0, min_pix=10, join_r=10, group_min_pix=1200)
    H, W = m.shape
    kpix = [np.nonzero(draw((H, W), k)) for k in K]
    used = set(); out = []
    for t in T:
        band = draw((H, W), t, 1, 11) > 0
        inside = [i for i, (yy, xx) in enumerate(kpix) if len(yy) and band[yy, xx].mean() >= COVER]
        if len(inside) >= MIN_K:
            out += [K[i] for i in inside]; used.update(inside)
        else:
            out.append(t); used.update(inside)
    if EXTRA:
        out += [K[i] for i in range(len(K)) if i not in used]
    sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}).set_index('id')
    gt = metric._parse_curves(sol.at[w, 'curves'], ValueError, w)
    pc = metric._parse_curves(json.dumps(out[:300]), metric.ParticipantVisibleError, w)
    return metric.score_well(gt, pc, metric._parse_zone(sol.at[w, 'zone']), details=True, chunk=metric.WINDOW)


if __name__ == '__main__':
    for te, tr in (('val40', 'hold40'), ('hold40', 'val40')):
        ids = open(f'data/{te}_ids.txt').read().split()
        with Pool(6) as pool:
            r = np.array([x for x in pool.map(run, [(i, f'work/crows_cache/{TAG}/filter_{tr}.txt') for i in ids]) if x is not None])
        print(f'{te} THR {THR} MIN_K {MIN_K} COVER {COVER} EXTRA {EXTRA}: S {r[:,0].mean():.4f} pairs {r[:,1].mean():.2f} '
              f'missed {r[:,2].mean():.2f} spurious {r[:,3].mean():.2f}', flush=True)
