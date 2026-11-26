"""Validate a submission for rogii-2-wellbore-curve-tracing against the rules in AGENTS.md / metric.py.

Usage: python -I validate_submission.py <submission.csv|submission.csv.zip> <sample_submission.csv> <metric_dir>
"""
import io, json, math, sys, zipfile

import pandas as pd

sub_path, sample_path, metric_dir = sys.argv[1:4]
sys.path.insert(0, metric_dir)
import metric  # official competition metric.py

errors = []

if sub_path.endswith(".zip"):
    with zipfile.ZipFile(sub_path) as z:
        csvs = [n for n in z.namelist() if n.endswith(".csv")]
        if len(csvs) != 1:
            sys.exit(f"FAIL: zip must hold exactly one csv, found {csvs}")
        sub = pd.read_csv(io.BytesIO(z.read(csvs[0])), dtype=str, keep_default_na=False)
else:
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)

if list(sub.columns) != ["id", "curves"]:
    errors.append(f"columns must be ['id','curves'], got {list(sub.columns)}")
else:
    dup = sub["id"][sub["id"].duplicated()].tolist()
    missing = sorted(set(sample["id"]) - set(sub["id"]))
    unknown = sorted(set(sub["id"]) - set(sample["id"]))
    if dup: errors.append(f"{len(dup)} duplicate ids, e.g. {dup[:3]}")
    if missing: errors.append(f"{len(missing)} missing ids (score 0), e.g. {missing[:3]}")
    if unknown: errors.append(f"{len(unknown)} unknown ids, e.g. {unknown[:3]}")

    for wid, cell in zip(sub["id"], sub["curves"]):
        try:
            curves = json.loads(cell) if cell.strip() else []
        except json.JSONDecodeError as e:
            errors.append(f"{wid}: invalid JSON ({e})"); continue
        if not isinstance(curves, list):
            errors.append(f"{wid}: curves is not a list"); continue
        if len(curves) > metric.MAX_CURVES:
            errors.append(f"{wid}: {len(curves)} curves > {metric.MAX_CURVES}")
        npts = 0
        for c in curves:
            if not isinstance(c, list):
                errors.append(f"{wid}: a curve is not a list"); break
            # metric.py applies the length limit to every part (the stretch between two nulls), not to the whole curve
            length, prev, longest = 0.0, None, 0.0
            for p in c:
                if p is None:
                    longest = max(longest, length)
                    length, prev = 0.0, None
                    continue
                npts += 1
                if (not isinstance(p, list) or len(p) != 2
                        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p)):
                    errors.append(f"{wid}: bad point {p!r}"); break
                if any(abs(v) > metric.MAX_COORD for v in p):
                    errors.append(f"{wid}: coordinate > {metric.MAX_COORD}"); break
                if any(isinstance(v, float) for v in p):
                    errors.append(f"{wid}: non-integer coordinate {p} (AGENTS.md asks for whole numbers)"); break
                if prev is not None:
                    length += math.dist(prev, p)
                prev = p
            longest = max(longest, length)
            if longest > metric.MAX_CURVE_LENGTH:
                errors.append(f"{wid}: a curve part is {longest:.0f} px long > {metric.MAX_CURVE_LENGTH}")
        if npts > metric.MAX_POINTS:
            errors.append(f"{wid}: {npts} points > {metric.MAX_POINTS}")

# The official parser must also accept every row (raises ParticipantVisibleError otherwise).
if not errors:
    for wid, cell in zip(sub["id"], sub["curves"]):
        try:
            metric._parse_curves(cell, metric.ParticipantVisibleError, f"id {wid}")
        except metric.ParticipantVisibleError as e:
            errors.append(f"{wid}: metric parser: {e}")
        except TypeError:
            break  # parser signature differs; skip this extra check

if errors:
    print(f"FAIL: {len(errors)} problem(s)")
    for e in errors[:50]: print("  -", e)
    sys.exit(1)
print(f"PASS: {len(sub)} rows, format matches sample_submission and metric limits")
