#!/bin/bash
# sq.sh KEY "i j k ..." [UM] [WAITFOR]   (lead thread, 23 Dec) first look at a scroll nobody has read, fast version.
# Two loops at once: (1) grow the listed seeds of sweeps/KEY/seeds_sheet.json three at a time (grow and render only), wiping the
# grid and scan caches after each batch (four at once filled a 69 GB disk); (2) for every grown sheet: fast depth scan at nine
# depths (depthscan/fast/depthscan_fast.py, about 4 min), then crk.py = crack map at 33 depths and every letter-size ink mark
# ranked by cracks (cracks.json, both.txt, both.jpg in the scan folder), and at the end the line test (rows_KEY.txt).
# UM = voxel size of the scan (default 8.64). WAITFOR = text that must appear in q.log before the first scan starts.
# Needs kit/setup.sh, depthscan/fast/setup_fast.sh, the crack finder's files in /tmp/vc/crack, crk.py in /tmp/vc/sw3.
# Progress: /tmp/vc/sw3/q.log. Background jobs die when a turn ends: start with nohup and wait in the foreground.
KEY=$1; IDX=$2; UM=${3:-8.64}; WF=$4; Q=/tmp/vc/sw3/q.log; R=/tmp/vc/vcimg/rootfs/work
SW=/tmp/vc/repo/sweeps/$KEY; DS=/tmp/vc/repo/depthscan/$KEY; PY="nice /tmp/vc/env314/bin/python -I"
export VILLA_SRC=/tmp/vc/villa/vesuvius/src
cd /tmp/vc/sw3; mkdir -p crk; rm -f grown_$KEY tried_$KEY; touch tried_$KEY
grow() {
  n=0
  flush() { wait; rm -rf $R/ng_${KEY}_0 $R/ng_${KEY}_1 $R/ng_${KEY}_2 /tmp/vc/sw3/w0/ct_${KEY}_* /tmp/vc/sw3/w1/ct_${KEY}_* /tmp/vc/sw3/w2/ct_${KEY}_*; }
  for i in $IDX; do
    ( export WORK=/tmp/vc/sw3/w$((n%3)) TAG=_$((n%3)) THREADS=1 GROW_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=passive GROW_CACHE=1500000000 NG_GB=6 CT_GB=3 INK_BF16=1
      mkdir -p $WORK; MODELS='{}' $PY /tmp/vc/repo/kit/sweep.py $KEY --seed-start $i --patches 1 > grow_${KEY}_$i.log 2>&1; echo "$(date -u +%H:%M) rc $? grow $KEY seed $i" >> $Q ) &
    n=$((n+1)); if [ $((n%3)) -eq 0 ]; then flush; fi
  done; flush
  echo "$(date -u +%H:%M) grows done $KEY $(df -h /tmp | tail -1 | awk '{print $4}') free" >> $Q; touch /tmp/vc/sw3/grown_$KEY
}
scan() {
  if [ -n "$WF" ]; then until grep -q "$WF" $Q; do sleep 20; done; fi
  while true; do
    did=0
    for d in $SW/s[0-9]*; do
      [ -f $d/meta.json ] || continue; b=$(basename $d); s=${b:0:4}; o=$DS/$s
      [ -f $o/scan.json ] && continue; grep -qx $s tried_$KEY && continue
      [ -n "$(find $d -newermt '-90 seconds' -print -quit)" ] && continue      # still being written
      echo $s >> tried_$KEY; did=1
      KEEP_STACK=1 $PY /tmp/vc/repo/depthscan/fast/depthscan_fast.py $d --key $KEY --out $o --overlap 0.25 --workers 4 > ds_${KEY}_$s.log 2>&1; echo "$(date -u +%H:%M) rc $? scan $KEY $s" >> $Q
      st=/tmp/vc/depthscan/${KEY}_$b/stack.npy
      if [ -f $st ]; then rm -f crk/$s.npy; CF_KEY=$KEY $PY crk.py $st $o $UM > crk/crk_${KEY}_$s.log 2>&1; echo "$(date -u +%H:%M) rc $? marks $KEY $s" >> $Q; rm -f $st crk/$s.npy; fi
    done
    if [ $did -eq 0 ]; then [ -f grown_$KEY ] && break; sleep 30; fi
  done
  $PY /tmp/vc/repo/depthscan/rowscore.py $DS/s* > rows_$KEY.txt 2>&1
  echo "$(date -u +%H:%M) done $KEY" >> $Q
}
grow & scan; wait
