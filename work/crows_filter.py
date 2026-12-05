"""Learned keep/drop filter for colour_rows curves. Cross-fitted on the two b12 sets (train val40 -> score hold40 and
the other way round), scored with the official metric at several thresholds.
usage: python work/crows_filter.py [KW json for colour_row_curves]   (cache: work/crows_cache/)"""
import sys, os, json, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None
sys.path[:0] = ['src', 'data']
import colour_rows, metric, curve_feats

KW = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
TAG = (sys.argv[2] if len(sys.argv) > 2 else "default")
CACHE = f'work/crows_cache/{TAG}'
os.makedirs(CACHE, exist_ok=True)


def build(w):
    f = f'{CACHE}/{w}.pkl'
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    p = np.asarray(Image.open(f'data/prob_host/{w}.png')); m = p >= int(round(float(os.environ.get('MTHR', 0.4)) * 255))
    rgb = np.asarray(Image.open(f'data/train_images_b12/{w}.tif').convert('RGB'))
    L = np.asarray(Image.open(f'data/train_masks_b12/{w}.png'))
    d, (iy, ix) = ndi.distance_transform_edt(L == 0, return_indices=True)
    lab = np.where(d <= 3, L[iy, ix], 0)
    c = colour_rows.colour_row_curves(m, rgb, **KW, **({'extra': colour_rows.ridge(p, int(os.environ['RIDGE']))} if os.environ.get('RIDGE') else {}))
    X = curve_feats.feats(c, p, rgb)
    info = []
    for cv in c:
        P = np.array([q for q in cv if q is not None]).astype(int)
        l = lab[np.clip(P[:, 1], 0, L.shape[0] - 1), np.clip(P[:, 0], 0, L.shape[1] - 1)]
        dom = np.bincount(l[l > 0]).argmax() if (l > 0).any() else 0
        info.append(((l > 0).mean(), dom, P[:, 1].min(), P[:, 1].max(), len(P)))
    best = {}
    for i, (on, dom, y0, y1, n) in enumerate(info):
        if on >= 0.5:
            for wd in range(y0 // 1600, y1 // 1600 + 1):
                if (dom, wd) not in best or info[best[(dom, wd)]][4] < n:
                    best[(dom, wd)] = i
    y = np.zeros(len(c)); y[sorted(set(best.values()))] = 1
    r = (w, c, X, y)
    pickle.dump(r, open(f, 'wb'))
    return r


def score(args):
    w, curves = args
    sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}).set_index('id')
    gt = metric._parse_curves(sol.at[w, 'curves'], ValueError, w)
    pc = metric._parse_curves(json.dumps(curves), metric.ParticipantVisibleError, w)
    return metric.score_well(gt, pc, metric._parse_zone(sol.at[w, 'zone']), details=True, chunk=metric.WINDOW)


if __name__ == '__main__':
    import lightgbm as lgb
    sets = {s: open(f'data/{s}_ids.txt').read().split() for s in ('val40', 'hold40')}
    with Pool(6) as pool:
        data = {s: pool.map(build, ids) for s, ids in sets.items()}
        for tr, te in (('val40', 'hold40'), ('hold40', 'val40')):
            Xtr = np.concatenate([d[2] for d in data[tr]]); ytr = np.concatenate([d[3] for d in data[tr]])
            bst = lgb.train(dict(objective='binary', learning_rate=0.05, num_leaves=15, min_data_in_leaf=20,
                                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0),
                            lgb.Dataset(Xtr, ytr), 300)
            print(f'train {tr} ({len(ytr)} curves, {ytr.mean():.0%} keep) -> score {te}')
            rows = []
            for t in (None, 0.1, 0.15, 0.2, 0.25, 0.3, 'oracle'):
                jobs = []
                for w, c, X, y in data[te]:
                    if t is None:
                        keep = np.ones(len(c), bool)
                    elif t == 'oracle':
                        keep = y > 0
                    else:
                        keep = bst.predict(X) >= t if len(c) else np.zeros(0, bool)
                    jobs.append((w, [cv for cv, k in zip(c, keep) if k]))
                r = np.array([x for x in pool.map(score, jobs) if x is not None])
                print(f'  thr {str(t):6s} S {r[:,0].mean():.4f} pairs {r[:,1].mean():.2f} missed {r[:,2].mean():.2f} spurious {r[:,3].mean():.2f}', flush=True)
            imp = sorted(zip(bst.feature_importance('gain'), curve_feats.FEATS), reverse=True)[:8]
            print('  top features:', ', '.join(f'{n}' for _, n in imp))
            bst.save_model(f'{CACHE}/filter_{tr}.txt')
