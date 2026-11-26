#!/bin/zsh
# usage: src/dl.sh <file-in-competition> ...   (downloads into data/, unzips)
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"
export KAGGLE_API_TOKEN="$(tr -d '[:space:]' < "$P/token.txt")"
for f in "$@"; do
  [ -e "$P/data/$f" ] && continue
  mkdir -p "$P/data/$(dirname $f)"
  "$P/.venv/bin/kaggle" competitions download rogii-2-wellbore-curve-tracing -f "$f" -p "$P/data" -q >/dev/null 2>&1
  z="$P/data/$(basename $f).zip"; [ -f "$z" ] && (cd "$P/data/$(dirname $f)" && unzip -joq "$z" && rm "$z")
  [ -e "$P/data/$f" ] && echo "ok $f" || echo "FAIL $f"
done
