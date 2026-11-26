#!/bin/zsh
# Wait for hosen42/rogii2-host-variants, download its outputs, validate every variant zip, submit the valid ones in order.
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"; cd "$P"
export KAGGLE_API_TOKEN="$(tr -d '[:space:]' < token.txt)"; K=.venv/bin/kaggle; SLUG=rogii2-host-variants
while true; do
  st=$($K kernels status hosen42/$SLUG 2>&1 | tail -1); echo "$(date -u +%H:%M) $st"
  case "$st" in *RUNNING*|*QUEUED*|*429*|*rror\ *) sleep 300;; *) break;; esac
done
[[ "$st" == *COMPLETE* ]] || { echo "not complete: $st"; exit 1; }
out=work/kout/$SLUG; rm -rf $out; mkdir -p $out
for i in 1 2 3; do $K kernels output hosen42/$SLUG -p $out > $out/download.txt 2>&1 && break; sleep 120; done
ls -la $out; grep -h -E "FAILED|wrote|TIME BUDGET|test wells" $out/*.log 2>/dev/null | tail -12
for v in t1_thr40_g1200 t3_thr50_g800 t2_thr30_g800 t4_thr40_g800 t5_dup2_thr15; do
  f=$out/$v.csv.zip
  [[ -f $f ]] && .venv/bin/python -I validate_submission.py $f data/sample_submission.csv data > $out/validate_$v.txt 2>&1
  if [[ -f $f ]] && grep -q "^PASS" $out/validate_$v.txt; then
    echo "$(date -u +%H:%M) $v valid -> submit"
    $K competitions submit -c rogii-2-wellbore-curve-tracing -f $f -m "host unet weights + tour linking $v (local val40/hold40 see work/sweep_*.txt)" 2>&1 | tail -1
  else
    echo "$(date -u +%H:%M) $v NOT submitted"; head -5 $out/validate_$v.txt 2>/dev/null
  fi
done
