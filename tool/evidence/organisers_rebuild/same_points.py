"""This tool at exactly the points that theirs_direct.py gave to the organisers' vc_tomography_composite: how long, and is it the same picture?

    python same_points.py OUT MESH

Their slice number and ours differ by 2 here (they number from the first usable camera row), and across the scroll the two frames
differ by 0.2 and 0.3 voxels, because the axis leans and each tool pins it at another height. SHIFT takes that out."""
import os
import sys
import time

import cv2
import numpy as np

from sheet import TOOL, points
import backproject

SHIFT = [0.2, 0.3, 1.9]  # x, y, z
out, mesh = sys.argv[1:3]
at, _ = points(out, mesh)
theirs = np.load(f"{out}/direct.npy")
ok = np.isfinite(theirs)
began = time.time()
scan = backproject.Scan(f"{TOOL}/geometry/PHerc1203.npz")
matrix = np.array(scan.info["published_to_rebuilt"])
q = at[ok].astype("f8") @ matrix[:, :3].T + matrix[:, 3] + SHIFT
order = np.argsort(np.round(q[:, 2] / 4), kind="stable")
values = np.empty(len(q), "f4")
values[order] = scan.rebuild(*q[order].T.astype("f4"), threads=os.cpu_count()).sum(0)
print(f"{len(q) / 1e6:.2f} million points in {time.time() - began:.0f} s on {os.cpu_count()} cores")
ours = np.zeros(theirs.shape, "f4")
ours[ok] = values
soft = lambda a: np.stack([cv2.GaussianBlur(layer, (0, 0), 20) for layer in a])
weight = soft(ok.astype("f4")) + 1e-6
flat = [(a - soft(a) / weight)[ok] for a in (ours, np.where(ok, theirs, 0).astype("f4"))]
print(f"correlation, after taking out brightness changes wider than 20 pixels: {np.corrcoef(*flat)[0, 1]:.3f}")
print(f"contrast, theirs over ours: {flat[1].std() / flat[0].std():.3f}")
