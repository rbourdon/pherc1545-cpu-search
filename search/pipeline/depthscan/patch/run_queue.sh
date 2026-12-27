P=/tmp/vc/repo/depthscan/patch; export WORK=${WORK:-/tmp/vc/patchq}; mkdir -p $WORK; PY=${PY:-/tmp/vc/env314/bin/python}
tail -n +2 $P/${Q:-QUEUE.csv} | awk -F, -v o="$1" -v m="${2:-1}" '$16==o && $2>=m {print $1,$6,$7,$8,$5}' | while read id x y z s; do
  [ -f $WORK/$id/picture.jpg ] && continue
  echo "== $id $x $y $z $s $(date -u +%H:%MZ)"; $PY -I $P/patch.py $id $x $y $z $s 2>&1 | tail -30 > $WORK/$id.txt; $PY -I $P/near.py $WORK/$id/mesh $x $y $z 2>&1 | tail -1 | tee -a $WORK/$id.txt; rm -rf $WORK/$id/trace $WORK/$id/raw.npy $WORK/$id/*.npz 2>/dev/null
done; echo "queue of $1 finished $(date -u +%H:%MZ)"
