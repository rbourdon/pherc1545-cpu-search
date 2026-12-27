#!/bin/bash
# crk_tile.sh X0 Z0 : as blanket.sh, with crk_read.py for the reading step (one face away from the middle, crack nets on every level). Set YC, the y of the roll's middle
set -uo pipefail; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KIT=/tmp/vc/repo/kit SCROLL=PHerc1545; B=/tmp/vc/repo/depthscan/blanket; PY="/tmp/vc/env314/bin/python -I"; W=/tmp/vc/blanket/PHerc1545_x$1_z$2; mkdir -p $W/slope $W/ink $W/ct
[ -f $W/plan.json ] || $PY $B/blanket.py plan $W y $1 $2; grep -q empty $W/plan.json && exit 0
if [ ! -f $W/H.npy ]; then for i in 0 1; do $PY $B/blanket.py slope $W y $1 $2 $i 2 & done; wait; $PY $B/blanket.py levels $W y $1 $2; rm -rf $W/slope; fi
if [ ! -f $W/done ]; then rm -rf $W/todo $W/ct; mkdir -p $W/todo $W/ct; $PY $B/blanket.py fetch $W y $1 $2 & for i in 1 2 3 4; do $PY $B/crk_read.py read $W y $1 $2 $i >> $W/read.log 2>&1 & done; wait; n=$(ls $W/ink/*.json | wc -l); echo "levels read $n"; rm -rf $W/ct; touch $W/done; fi
$PY $B/blanket.py table $W y $1 $2
