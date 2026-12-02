#!/bin/zsh
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"; cd "$P"
export KAGGLE_API_TOKEN="$(tr -d '[:space:]' < token.txt)"; K=.venv/bin/kaggle; SLUG=rogii2-crows-variants
sleep 120
while true; do st=$($K kernels status hosen42/$SLUG 2>&1 | tail -1); echo "$(date -u +%H:%M) $st"
  case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) break;; *) sleep 300;; esac; done
out=work/kout/c5; rm -rf $out; mkdir -p $out
$K kernels output hosen42/$SLUG -p $out --file-pattern 'c5_k20|\.log$' > $out/download.txt 2>&1
grep -h -o '"data":"[^"]*' $out/*.log | grep -E "FAILED|wrote|wells" | tail -8
f=$out/c5_k20.csv.zip
.venv/bin/python -I validate_submission.py $f data/sample_submission.csv data > $out/validate.txt 2>&1
if grep -q "^PASS" $out/validate.txt && [[ $(date -u +%Y-%m-%d) == "$DAY" ]]; then
  $K competitions submit -c rogii-2-wellbore-curve-tracing -f $f -m "colour_rows (merge 10px same ink / 5px other ink) + LightGBM filter with duplicate features, keep 0.2" 2>&1 | tail -1
else echo "NOT submitted (validation or day changed)"; cat $out/validate.txt | head -3; fi
