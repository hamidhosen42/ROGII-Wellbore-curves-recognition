#!/bin/zsh
# Wait for each Kaggle kernel, download its output, validate it, and submit only if the validator passes.
# usage: src/watch_submit.sh "<kernel-slug>:<zip name>:<message>" ...
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"
cd "$P"
export KAGGLE_API_TOKEN="$(tr -d '[:space:]' < token.txt)"
K=.venv/bin/kaggle
typeset -A done
while true; do
  left=0
  for spec in "$@"; do
    slug=${spec%%:*}; rest=${spec#*:}; zip=${rest%%:*}; msg=${rest#*:}
    [[ -n ${done[$slug]} ]] && continue
    st=$($K kernels status hosen42/$slug 2>&1 | tail -1)
    case "$st" in
      *RUNNING*|*QUEUED*) left=1; continue;;
      *COMPLETE*)
        out="work/kout/$slug"; rm -rf "$out"; mkdir -p "$out"
        $K kernels output hosen42/$slug -p "$out" >/dev/null 2>&1
        grep -h -E "FAILED|done,|wrote" "$out"/*.log 2>/dev/null | tail -3
        f="$out/$zip"
        nfail=$(cat "$out"/*.log 2>/dev/null | grep -c FAILED)
        if (( nfail > 5 )); then echo "$(date +%H:%M) $slug: $nfail FAILED wells -> NOT submitted"; done[$slug]=1; continue; fi
        if [[ -f "$f" ]] && .venv/bin/python -I validate_submission.py "$f" data/sample_submission.csv data | tee "$out/validate.txt" | grep -q '^PASS'; then
          echo "$(date +%H:%M) $slug: valid -> submitting"
          $K competitions submit -c rogii-2-wellbore-curve-tracing -f "$f" -m "$msg" 2>&1 | tail -1
        else
          echo "$(date +%H:%M) $slug: NOT submitted (missing or invalid output)"; cat "$out/validate.txt" 2>/dev/null | head -5
        fi
        done[$slug]=1;;
      *) echo "$(date +%H:%M) $slug: status $st - not submitted"; done[$slug]=1;;
    esac
  done
  (( left )) || break
  sleep 300
done
echo "all kernels handled"
$K competitions submissions rogii-2-wellbore-curve-tracing 2>&1 | head -8
