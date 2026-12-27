"""Cut the three test pieces out of a published sheet of PHerc0841, and take the known ink under them.

    python pieces.py WORK        writes WORK/k/mesh, WORK/r/mesh, WORK/l/mesh (tifxyz) and WORK/PIECE/known_ink.npy

The sheet is the published segment 20260220214732. The known ink is the organisers' own ink map of the scroll's 2.4 um scan on that
sheet (their file, fetched here and not kept in this folder)."""
import json
import os
import sys
import urllib.request

import cv2
import numpy as np
import tifffile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import remote

SHEET = "PHerc0841/segments/20260220214732-auto_grown_20260220144552896"
MESH = f"{SHEET}/mesh/20260220214732-on-20250821151531-9.366um.tifxyz"
INK = f"{SHEET}/ink-detection/PHerc0841-20260220214732-2.403um-0.22m-77keV-volume-20260319124803-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"
PIECES = {"k": (134, 176, 88, 139), "r": (134, 176, 138, 180), "l": (134, 176, 38, 89)}  # rows and columns of the mesh, 20 voxels a step

work = sys.argv[1]
os.makedirs(work, exist_ok=True)


def fetch(path):
    where = f"{work}/{os.path.basename(path)}"
    if not os.path.exists(where):
        urllib.request.urlretrieve(remote.BUCKET + path, where)
    return tifffile.imread(where)


xyz = {k: fetch(f"{MESH}/{k}.tif") for k in "xyz"}
rows, cols = xyz["x"].shape
ink = cv2.resize(fetch(INK), (cols * 20, rows * 20), interpolation=cv2.INTER_AREA)
for name, (r0, r1, c0, c1) in PIECES.items():
    os.makedirs(f"{work}/{name}/mesh", exist_ok=True)
    for k, a in xyz.items():
        tifffile.imwrite(f"{work}/{name}/mesh/{k}.tif", a[r0:r1, c0:c1])
    json.dump({"format": "tifxyz", "type": "seg", "uuid": f"20260220214732 rows {r0} to {r1}, columns {c0} to {c1}", "scale": [0.05, 0.05]}, open(f"{work}/{name}/mesh/meta.json", "w"))
    np.save(f"{work}/{name}/known_ink.npy", ink[r0 * 20 : r1 * 20, c0 * 20 : c1 * 20])
