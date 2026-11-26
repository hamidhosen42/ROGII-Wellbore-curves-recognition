#!/bin/zsh
# Overnight sweep of linking variants on cached host probability maps. Results: work/sweep_host.txt
# Stage 1 on val40 (tuning), then the best few are re-checked on hold40 by hand.
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"
cd "$P"
OUTF=work/sweep_host.txt
run() { CFG="$1" PROCS=6 .venv/bin/python src/eval_host.py data/val40_ids.txt 2>/dev/null | tail -1 | tee -a $OUTF; }
echo "=== $(date) val40" >> $OUTF
run '{"method":"host","thr":0.15}'                                   # host defaults (reference)
for t in 0.08 0.10 0.12 0.20 0.25 0.30; do run "{\"method\":\"host\",\"thr\":$t}"; done
for g in 0 500 3000 6000; do run "{\"method\":\"host\",\"thr\":0.15,\"gap_max\":$g}"; done
for c in 60 160 250; do run "{\"method\":\"host\",\"thr\":0.15,\"col_max\":$c}"; done
for m in 50 200 400 800; do run "{\"method\":\"host\",\"thr\":0.15,\"min_track\":$m}"; done
for d in 6 20 30; do run "{\"method\":\"host\",\"thr\":0.15,\"dx_base\":$d}"; done
for s in 0.03 0.12; do run "{\"method\":\"host\",\"thr\":0.15,\"dx_slope\":$s}"; done
run '{"method":"host","thr":0.15,"simplify":2.0}'
# my tour linking on the same maps (for comparison)
run '{"method":"tour","thr":0.15,"dup":2,"min_pix":10,"join_r":6,"group_min_pix":400}'
run '{"method":"tour","thr":0.15,"dup":2,"min_pix":10,"join_r":10,"group_min_pix":400}'
echo "=== done $(date)" >> $OUTF
