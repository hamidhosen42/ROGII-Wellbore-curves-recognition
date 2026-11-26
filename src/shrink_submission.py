"""Make a submission smaller without re-running inference: re-simplify every curve part (Ramer-Douglas-Peucker) with a
larger tolerance. tol=2 px keeps every point within 2 px of the original polyline, inside the metric's 4 px tolerance.

Usage: .venv/bin/python src/shrink_submission.py <in.csv.zip> <out.csv.zip> [tol]
       --check <ids.txt-of-b12 wells is not needed here; score impact is measured separately on b12>
"""
import io, json, os, sys, zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from link import _simplify  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0


def shrink_curve(c):
    out, part = [], []
    for p in c + [None]:
        if p is None:
            if len(part) >= 2:
                q = _simplify(np.asarray(part, float), tol)
                if out:
                    out.append(None)
                out += [[int(x), int(y)] for x, y in q]
            part = []
        else:
            part.append(p)
    return out


def shrink_cell(cell):
    curves = [s for s in (shrink_curve(c) for c in json.loads(cell)) if len([p for p in s if p]) >= 2]
    return json.dumps(curves, separators=(",", ":"))


with zipfile.ZipFile(src) as z:
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    df = pd.read_csv(io.BytesIO(z.read(name)), dtype=str, keep_default_na=False)
before = df.curves.str.len().sum()
df["curves"] = [shrink_cell(c) for c in df.curves]
after = df.curves.str.len().sum()
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("submission.csv", df.to_csv(index=False))
print(f"csv text {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB; zip {os.path.getsize(src) / 1e6:.0f} MB -> "
      f"{os.path.getsize(dst) / 1e6:.0f} MB (tol {tol})")
