#!/bin/zsh
# After hosen42/rogii2-crows is COMPLETE: push the CPU variants kernel, wait, download its zips, validate, submit each.
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"; cd "$P"
export KAGGLE_API_TOKEN="$(tr -d '[:space:]' < token.txt)"; K=.venv/bin/kaggle; SLUG=rogii2-crows-variants
until $K kernels status hosen42/rogii2-crows 2>&1 | grep -q -E "COMPLETE|ERROR|CANCEL"; do sleep 300; done
$K kernels status hosen42/rogii2-crows 2>&1 | grep -q COMPLETE || { echo "GPU kernel did not complete"; exit 1; }
$K kernels push -p kaggle/kernel_$SLUG 2>&1 | tail -1; echo "$(date -u +%H:%M) pushed $SLUG"
sleep 120
while true; do
  st=$($K kernels status hosen42/$SLUG 2>&1 | tail -1); echo "$(date -u +%H:%M) $st"
  case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) break;; *) sleep 300;; esac
done
out=work/kout/$SLUG; rm -rf $out; mkdir -p $out
for i in 1 2 3; do $K kernels output hosen42/$SLUG -p $out > $out/download.txt 2>&1 && break; sleep 120; done
grep -h -o '"data":"[^"]*' $out/*.log 2>/dev/null | grep -E "FAILED|wrote|TIME|wells" | tail -12
for v in c_t40_k20 c_t40_k10 c_t50_k10 c_t30_k15; do
  f=$out/$v.csv.zip
  [[ -f $f ]] && .venv/bin/python -I validate_submission.py $f data/sample_submission.csv data > $out/validate_$v.txt 2>&1
  if [[ -f $f ]] && grep -q "^PASS" $out/validate_$v.txt; then
    echo "$(date -u +%H:%M) $v valid -> submit"
    $K competitions submit -c rogii-2-wellbore-curve-tracing -f $f -m "host unet + colour_rows + LightGBM filter, variant $v (mask thr/keep thr)" 2>&1 | tail -1
  else
    echo "$(date -u +%H:%M) $v NOT submitted"; head -3 $out/validate_$v.txt 2>/dev/null
  fi
done
