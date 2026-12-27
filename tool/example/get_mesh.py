"""Fetch the example's mesh: a 3.7 x 5.9 mm corner of a sheet of PHerc0841 that the organisers published (segment 20260220214732)."""
import json
import os
import sys
import urllib.request

import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import remote

MESH = "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz"
ROWS, COLUMNS = slice(134, 155), slice(52, 85)  # 20 voxels of the scan from one to the next
out = f"{HERE}/work/mesh.tifxyz"
os.makedirs(out, exist_ok=True)
for k in "xyz":
    whole, _ = urllib.request.urlretrieve(f"{remote.BUCKET}{MESH}/{k}.tif")
    tifffile.imwrite(f"{out}/{k}.tif", tifffile.imread(whole)[ROWS, COLUMNS])
    os.remove(whole)
json.dump({"format": "tifxyz", "type": "seg", "uuid": "example", "scale": [0.05, 0.05]}, open(f"{out}/meta.json", "w"))
print("wrote", out)
