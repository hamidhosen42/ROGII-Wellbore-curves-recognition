#!/bin/zsh
# Wait for hosen42/rogii2-crows, download only submission + log, validate, submit once if valid.
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"; cd "$P"
export KAGGLE_API_TOKEN="$(tr -d '[:space:]' < token.txt)"; K=.venv/bin/kaggle; SLUG=rogii2-crows
while true; do
  st=$($K kernels status hosen42/$SLUG 2>&1 | tail -1); echo "$(date -u +%H:%M) $st"
  case "$st" in *RUNNING*|*QUEUED*) sleep 300;; *COMPLETE*|*ERROR*|*CANCEL*) break;; *) sleep 300;; esac
done
out=work/kout/$SLUG; rm -rf $out; mkdir -p $out
for i in 1 2 3; do $K kernels output hosen42/$SLUG -p $out --file-pattern 'submission\.csv\.zip|\.log$' > $out/download.txt 2>&1 && break; sleep 120; done
ls -la $out; grep -h -o '"data":"[^"]*' $out/*.log 2>/dev/null | grep -E "FAILED|wrote|TIME|test wells|inferred" | tail -15
[[ "$st" == *COMPLETE* ]] || { echo "not complete: $st"; exit 1; }
f=$out/submission.csv.zip
[[ -f $f ]] && .venv/bin/python -I validate_submission.py $f data/sample_submission.csv data > $out/validate.txt 2>&1
if [[ -f $f ]] && grep -q "^PASS" $out/validate.txt; then
  echo "$(date -u +%H:%M) valid -> submit"
  $K competitions submit -c rogii-2-wellbore-curve-tracing -f $f -m "host unet weights + colour_rows linking + LightGBM curve filter (thr 0.4, keep 0.3)" 2>&1 | tail -1
else
  echo "NOT submitted"; head -5 $out/validate.txt 2>/dev/null
fi
