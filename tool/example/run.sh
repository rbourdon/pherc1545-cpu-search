#!/usr/bin/env bash
# The worked example: rebuild a small sheet with known writing, compare it with what it should give, and draw the picture.
# About seven minutes on 4 cores; reads about 23 GB of the public frames without storing them.
#
#   bash install.sh && bash example/run.sh
set -euo pipefail
cd "$(dirname "$0")"
python=${PYTHON:-../venv/bin/python}
$python get_mesh.py
$python ../rebuild_sheet.py --scroll PHerc0841 --mesh work/mesh.tifxyz --out work/out
$python check.py
