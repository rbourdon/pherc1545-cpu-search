#!/usr/bin/env bash
# The whole comparison on PHerc1203, about an hour on 4 cores. VC: the bin folder of a vc_tomography environment; WORK: an empty folder;
# CACHE: the work folder of new_scroll/calibrate.sh for this scroll (only for the last two lines, their tool on the frames of a strip;
# that needs about 24 GB of memory and swap together).
set -euo pipefail
cd "$(dirname "$0")"
python=../../venv/bin/python
$python get_mesh.py "$WORK/mesh"
$python ../../rebuild_sheet.py --scroll PHerc1203 --mesh "$WORK/mesh" --out "$WORK/out" --z 8250 8850
"$VC/python" theirs.py "$WORK/out" "$WORK/mesh"
$python agreement.py "$WORK/out" "$WORK/mesh" published="$WORK/out/published" theirs="$WORK/out/theirs.npy" theirs_cubic="$WORK/out/theirs_cubic.npy" ours="$WORK/out" > agreement.txt
$python figure.py "$WORK/out" "$WORK/mesh" sheet.jpg
"$VC/python" theirs_direct.py "$WORK/out" "$WORK/mesh" "$CACHE" --slices 8550 8582
$python same_points.py "$WORK/out" "$WORK/mesh"
