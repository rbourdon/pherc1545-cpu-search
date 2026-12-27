"""Fetch the compared piece of a sheet of PHerc1203 that the organisers published: rows 63 to 113, columns 54 to 104 of its mesh.

    python get_mesh.py MESH"""
import json
import os
import sys
import urllib.request

import tifffile

import sheet  # puts the tool's folder on the path
import remote

SHEET, ROWS, COLUMNS = "PHerc1203/segments/raw/auto_grown_20251005230830031", slice(63, 114), slice(54, 105)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for k in "xyz":
    whole, _ = urllib.request.urlretrieve(f"{remote.BUCKET}{SHEET}/{k}.tif")
    tifffile.imwrite(f"{out}/{k}.tif", tifffile.imread(whole)[ROWS, COLUMNS])
    os.remove(whole)
json.dump({"format": "tifxyz", "type": "seg", "uuid": "20251005230830031, rows 63 to 113, columns 54 to 104", "scale": [0.05, 0.05]}, open(f"{out}/meta.json", "w"))
