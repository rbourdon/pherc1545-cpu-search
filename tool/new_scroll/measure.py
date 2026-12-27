"""Turn a finished vc_tomography calibration into the poses of every view, darks and flats, and pack them (see calibrate.sh).

Runs in the vc_tomography environment. The place of the published volume is left open; locate.py fills it in."""
import json
import os
import sys

import h5py
import numpy as np
from vc_tomography import geometry
from vc_tomography.recon import HelicalRecon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack import POSE, pack

scroll, projections, volume, name, work = sys.argv[1:6]
bucket = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
cal = json.load(open(f"{work}/geometry.json"))
pixel_um = cal["layout"]["pixel_um"]

# angle and height of every view of both scans; 4.1 and 6.1 are the turns at rest before and after the spiral 5.1
angles, heights = [], []
for scan in ("HA", "TA"):
    with h5py.File(f"{work}/{scan}.h5", "r") as f:
        parts = [f[e]["measurement"] for e in ("4.1", "5.1", "6.1")]
        turn = [np.asarray(m["mrsrot"], float) for m in parts]
        z = np.asarray(parts[1]["mrsz"], float)
    angles.append(np.concatenate(turn))
    heights.append(-np.concatenate([np.full(len(turn[0]), z[0]), z, np.full(len(turn[2]), z[-1])]) / (pixel_um / 1000))
first, count = len(turn[0]), len(turn[1])
found, _ = geometry.scan_poses(cal, angles, heights)
total = first + count + len(turn[2])
poses = {f"{s}_{k}": np.broadcast_to(np.asarray(q[k], float), (total,))[first : first + count] for s, q in zip(("HA", "TA"), found) for k in POSE}
poses.update({f"map_{k}": np.asarray(v) for k, v in (cal["parameters"].get("map") or cal["map"]).items()})
per_turn = round(360 / abs(np.median(np.diff(turn[1]))))

recon = HelicalRecon(f"{bucket}/{projections}", cache_dir=work, device="cpu", log=lambda *a: None)  # reduces darks and flats
flat = lambda x: np.stack([np.asarray(v) for v in x]) if isinstance(x, (list, tuple)) else np.asarray(x)
arrays = {k: flat(recon.arrays[k]) for k in ("main_dark", "main_flats", "companion_dark", "companion_flats")}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "geometry", f"{scroll}.npz")
pack(out, scroll, projections, name, pixel_um, count, per_turn, volume, poses, arrays, np.zeros((0, 8)), 0, notes="place in the published volume not measured yet")
print("wrote", os.path.normpath(out), count, "views,", per_turn, "a turn")
