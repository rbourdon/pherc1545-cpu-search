#!/bin/bash
# scout_queue.sh KEY "i j k ..."   (lead thread, 23 Dec; first look at a scroll nobody has read)
# Needs: kit/setup.sh done, seed list made (sweep.py KEY --patches 0), the crack finder's files in /tmp/vc/crack
# (copy extract/crack_finder/*.py and *.pt there; see its README), scratch folder /tmp/vc/sw3.
# Grows the listed seeds of sweeps/KEY/seeds_sheet.json three at a time (grow and render only, about 5 min a batch),
# wipes the grid and scan caches after each batch (seeds are far apart, nothing is reused; four at once filled a 69 GB disk),
# then per sheet: depth scan at nine depths (about 12 min), crack finder (CF_KEY picks the scroll), and at the end the line test.
# Progress: /tmp/vc/sw3/q.log. Results: depthscan/KEY/sNNN/, /tmp/vc/crack/out_KEY/, /tmp/vc/sw3/rows_KEY.txt.
# Background jobs die when a turn ends: start it with nohup and wait for q.log in the foreground.
KEY=$1; IDX=$2; Q=/tmp/vc/sw3/q.log; R=/tmp/vc/vcimg/rootfs/work
export VILLA_SRC=/tmp/vc/villa/vesuvius/src
cd /tmp/vc/sw3
n=0
flush() { wait; rm -rf $R/ng_${KEY}_0 $R/ng_${KEY}_1 $R/ng_${KEY}_2 /tmp/vc/sw3/w0/ct_* /tmp/vc/sw3/w1/ct_* /tmp/vc/sw3/w2/ct_*; }
for i in $IDX; do
  ( export WORK=/tmp/vc/sw3/w$((n%3)) TAG=_$((n%3)) THREADS=1 GROW_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=passive GROW_CACHE=1500000000 NG_GB=6 CT_GB=3 INK_BF16=1
    mkdir -p $WORK; MODELS='{}' nice /tmp/vc/env314/bin/python -I /tmp/vc/repo/kit/sweep.py $KEY --seed-start $i --patches 1 > grow_${KEY}_$i.log 2>&1; echo "$(date -u +%H:%M) rc $? grow $KEY seed $i" >> $Q ) &
  n=$((n+1)); if [ $((n%3)) -eq 0 ]; then flush; fi
done; flush
echo "$(date -u +%H:%M) grows done $KEY $(df -h /tmp | tail -1 | awk '{print $4}') free" >> $Q
for d in /tmp/vc/repo/sweeps/$KEY/s[0-9]*; do
  [ -f $d/meta.json ] || continue; s=$(basename $d); s=${s:0:4}; o=/tmp/vc/repo/depthscan/$KEY/$s; [ -f $o/scan.json ] && continue
  nice /tmp/vc/env314/bin/python -I /tmp/vc/repo/depthscan/depthscan.py $d --key $KEY --out $o --overlap 0.25 --workers 4 > ds_${KEY}_$s.log 2>&1; echo "$(date -u +%H:%M) rc $? scan $KEY $s" >> $Q
  ( cd /tmp/vc/crack && CF_KEY=$KEY nice /tmp/vc/env314/bin/python -I scan2.py /tmp/vc/crack/out_$KEY 3 $d >> /tmp/vc/sw3/crack_$KEY.log 2>&1; echo "$(date -u +%H:%M) rc $? cracks $KEY $s" >> $Q )
done
nice /tmp/vc/env314/bin/python -I /tmp/vc/repo/depthscan/rowscore.py /tmp/vc/repo/depthscan/$KEY/s* > rows_$KEY.txt 2>&1
echo "$(date -u +%H:%M) done $KEY" >> $Q
