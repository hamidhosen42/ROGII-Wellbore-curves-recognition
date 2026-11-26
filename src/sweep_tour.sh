#!/bin/zsh
P="/Users/md.hamidhosen/Documents/Kaggle/ROGII Wellbore curves recognition"; cd "$P"
OUTF=work/sweep_tour.txt; IDS=${IDS:-data/val40_ids.txt}
run() { CFG="$1" PROCS=6 .venv/bin/python src/eval_host.py $IDS 2>/dev/null | tail -1 | tee -a $OUTF; }
echo "=== $(date) $IDS" >> $OUTF
B='"method":"tour","min_pix":10'
for t in 0.08 0.25 0.4; do run "{$B,\"thr\":$t,\"dup\":2,\"join_r\":10,\"group_min_pix\":400}"; done
run "{$B,\"thr\":0.15,\"dup\":0,\"join_r\":10,\"group_min_pix\":400}"
run "{$B,\"thr\":0.15,\"dup\":3,\"join_r\":10,\"group_min_pix\":400}"
for j in 15 25; do run "{$B,\"thr\":0.15,\"dup\":2,\"join_r\":$j,\"group_min_pix\":400}"; done
for g in 200 800; do run "{$B,\"thr\":0.15,\"dup\":2,\"join_r\":10,\"group_min_pix\":$g}"; done
echo "=== done $(date)" >> $OUTF
