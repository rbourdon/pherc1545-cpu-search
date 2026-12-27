"""The same layers made by the organisers' vc_tomography_composite straight from the frames, on the processor (no graphics card).

    $VC/python theirs_direct.py OUT MESH CACHE [--slices A B]

CACHE is the folder of the scroll's calibration (WORK of new_scroll/calibrate.sh). Their tool wants the mesh in the rebuilt frame, so
it is written there point by point first; then it is given the filters of the published volumes. Writes OUT/direct.npy."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import tifffile

from sheet import TOOL, points

out, mesh, cache = sys.argv[1:4]
at, real = points(out, mesh)
info = json.loads(str(np.load(f"{TOOL}/geometry/PHerc1203.npz")["info"]))
matrix, axis = np.array(info["published_to_rebuilt"]), json.load(open(f"{cache}/geometry.json"))["parameters"]["scans"][1]["axis"]
p = at[len(at) // 2].astype("f8") @ matrix[:, :3].T + matrix[:, 3] + [axis, axis, 0]  # their slices count from a corner, ours from the axis
p[~real] = -1
surface = f"{out}/direct.tifxyz"
os.makedirs(surface, exist_ok=True)
for k, name in enumerate("xyz"):
    tifffile.imwrite(f"{surface}/{name}.tif", p[..., k].astype("f4"))
json.dump({"format": "tifxyz", "type": "seg", "uuid": "direct", "scale": [1.0, 1.0]}, open(f"{surface}/meta.json", "w"))
z = [int(v) for v in sys.argv[5:7]] if sys.argv[4:5] == ["--slices"] else [int(p[real][:, 2].min()) - 12, int(p[real][:, 2].max()) + 13]
command = [os.path.join(os.path.dirname(sys.executable), "vc_tomography_composite"), "--projections", f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{info['projections']}",
           "--cache_dir", cache, surface, "--z", *map(str, z), "--layers", str(len(at)), "--start", str(-(len(at) // 2)), "--direction", "+1", "--device", "cpu", "--chunk", "16",
           "--set", "filters=paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)", "--tag", "direct", "--out_root", out, "--overwrite", "--save_layers"]
print(" ".join(command), flush=True)
began = time.time()
subprocess.run(command, check=True)
print(f"took {time.time() - began:.0f} s", flush=True)
folder = f"{out}/direct"
crop = json.load(open(f"{folder}/composite.json"))["crop"]
direct = np.full((len(at),) + real.shape, np.nan, "f4")
for k, f in enumerate(sorted(os.listdir(f"{folder}/layers"))):
    layer = tifffile.imread(f"{folder}/layers/{f}")
    direct[k, crop["row0"] : crop["row0"] + crop["rows"], crop["col0"] : crop["col0"] + crop["cols"]] = layer
np.save(f"{out}/direct.npy", direct)
print(f"{np.isfinite(direct).sum() / 1e6:.2f} million points filled")
