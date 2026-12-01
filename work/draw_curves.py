"""Debug picture: image with GT (left) and predicted curves (right, one colour each) for rows y0..y1.
usage: python work/draw_curves.py <well> <y0> <y1> <method: mono|tour> [kw json]"""
import sys, json, numpy as np, pandas as pd
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
sys.path[:0] = ['src']
import mono, link, track, colour_rows
w, y0, y1, meth = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
p = np.asarray(Image.open(f'data/prob_host/{w}.png')); m = p >= 102
rgb = np.asarray(Image.open(f'data/train_images_b12/{w}.tif').convert('RGB'))
c = mono.mono_curves(m, rgb, **kw) if meth == 'mono' else colour_rows.colour_row_curves(m, rgb, **kw) if meth == 'crows' else link.mask_to_curves(m, None, dup=0, min_pix=10, join_r=10, group_min_pix=1200)
img = rgb[y0:y1]; H, W = img.shape[:2]
cols = [(255,0,0),(0,170,0),(0,0,255),(255,0,255),(0,190,190),(255,140,0),(120,0,200),(140,90,0),(0,0,0)]
A = Image.fromarray(img.copy()); dA = ImageDraw.Draw(A)
sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}).set_index('id')
for i, g in enumerate(json.loads(sol.at[w, 'curves'])):
    seg = []
    for q in g + [None]:
        if q is not None and y0 <= q[1] < y1: seg.append((q[0], q[1] - y0))
        else:
            if len(seg) > 1: dA.line(seg, fill=cols[i % 9], width=3)
            seg = []
sk = track.clean(m)
B = Image.fromarray(np.where(sk[y0:y1, :, None], 120, 245).repeat(3, 2).astype(np.uint8)); dB = ImageDraw.Draw(B)
k = 0
for cv in c:
    seg, hit = [], False
    for q in cv + [None]:
        if q is not None and y0 <= q[1] < y1: seg.append((q[0], q[1] - y0))
        else:
            if len(seg) > 1: dB.line(seg, fill=cols[k % 9], width=2); hit = True
            seg = []
    k += hit
out = Image.new('RGB', (2 * W + 10, H), 'white'); out.paste(A, (0, 0)); out.paste(B, (W + 10, 0))
s = min(1.0, 1400 / out.width, 1600 / H)
out.resize((int(out.width * s), int(H * s))).save('work/curves_debug.png'); print(meth, 'curves in view', k, 'total', len(c))
