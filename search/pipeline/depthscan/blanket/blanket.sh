#!/bin/bash
# blanket.sh X0 Z0 [AXIS]   reads every layer of a 1920 x 1920 tile through the full thickness of the scroll. See README.md. Restart it any time: finished levels are kept.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KIT=/tmp/vc/repo/kit SCROLL=${SCROLL:-PHerc1545}; H="$(cd "$(dirname "$0")" && pwd)"; PY="/tmp/vc/env314/bin/python -I $H/blanket.py"
B=$1; Z=$2; A=${3:-y}; J=${JOBS:-4}; W=/tmp/vc/blanket/${SCROLL}_$([ $A = y ] && echo x || echo y)${B}_z$Z; mkdir -p $W/slope $W/ink $W/ct
[ -f /tmp/vc/argus3_logits.xml ] || bash $H/../fast/setup_fast.sh
[ -f /tmp/vc/crack/near2.pt ] || { mkdir -p /tmp/vc/crack; cp $H/../../extract/crack_finder/{fast,net}.py $H/../../extract/crack_finder/{syn1,near2}.pt /tmp/vc/crack/; }
[ -f $W/plan.json ] || $PY plan $W $A $B $Z; grep -q empty $W/plan.json && exit 0
if [ ! -f $W/H.npy ]; then for i in 0 1; do $PY slope $W $A $B $Z $i 2 & done; wait; $PY levels $W $A $B $Z; rm -rf $W/slope; fi
if ! [ -f $W/done ]; then rm -rf $W/todo $W/ct; mkdir -p $W/todo $W/ct; $PY fetch $W $A $B $Z & P=""; for i in $(seq $J); do $PY read $W $A $B $Z $i >> $W/read.log 2>&1 & P="$P $!"; done; wait $P; touch $W/done; rm -rf $W/ct; fi
$PY table $W $A $B $Z
