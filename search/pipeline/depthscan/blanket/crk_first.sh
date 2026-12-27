#!/bin/bash
# crk_first.sh X0 Z0 : plan, slope and levels as blanket.sh, then only the crack nets on every level (about 25 minutes a tile). Then crackrank.py with CRACKS=1, then crk_places.py. Work folder ends in _crk
set -uo pipefail; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KIT=/tmp/vc/repo/kit SCROLL=${SCROLL:-PHerc1545}; B=/tmp/vc/repo/depthscan/blanket; PY="/tmp/vc/env314/bin/python -I"; W=/tmp/vc/blanket/${SCROLL}_x$1_z$2_crk; mkdir -p $W/slope $W/ink $W/ct $W/todo
[ -f $W/plan.json ] || $PY $B/blanket.py plan $W y $1 $2; grep -q empty $W/plan.json && exit 0
if [ ! -f $W/H.npy ]; then for i in 0 1 2 3; do $PY $B/blanket.py slope $W y $1 $2 $i 4 & done; wait; $PY $B/blanket.py levels $W y $1 $2; rm -rf $W/slope; fi
rm -rf $W/todo $W/ct; mkdir -p $W/todo $W/ct; $PY $B/blanket.py fetch $W y $1 $2 & for i in 1 2 3 4; do $PY $B/crk_first.py read $W y $1 $2 $i >> $W/read.log 2>&1 & done; wait; rm -rf $W/ct; echo levels $(ls $W/ink/*.json | wc -l)
