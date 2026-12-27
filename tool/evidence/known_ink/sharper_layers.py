"""PHerc0841's 2.4 um scan at the same points as the rebuilt layers, one value per 9.4 um pixel: what a perfect rebuild could show.

    python sharper_layers.py OUT MESH      OUT is rebuild_sheet.py's folder for that mesh; writes OUT/sharper/00.tif ..."""
import json
import os
import sys
import urllib.request

import numpy as np
import tifffile
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "organisers_rebuild")]
import grey
import remote
from rebuild_sheet import write_layers
from sheet import points

SHARP = "PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr"  # level 1 has voxels of 4.8 um
FIT = "PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json"  # the organisers' alignment of the two scans
LEFT = [0.2, -0.54, -1.28]  # what that alignment leaves on these pieces, in 9.4 um voxels (x, y, z), found by matching the scans
out, mesh = sys.argv[1:3]
at, real = points(out, mesh)
fit = np.array(json.load(urllib.request.urlopen(remote.BUCKET + FIT))["transformation_matrix"])[:3]
back, sharp = np.linalg.inv(fit[:, :3]), remote.PublishedVolume(SHARP, 1)
layers = np.zeros(at.shape[:3], "f4")
for a in range(0, at.shape[1], 60):
    for b in range(0, at.shape[2], 250):
        q = at[:, a : a + 60, b : b + 250].astype("f8") + LEFT
        i = (((q.reshape(-1, 3) - fit[:, 3]) @ back.T - 0.5) / 2)[:, ::-1]
        lo, hi = np.floor(i.min(0)).astype(int) - 6, np.ceil(i.max(0)).astype(int) + 7
        box = nd.gaussian_filter(sharp.box(lo, hi).astype("f4"), 0.68)  # as wide as 0.35 voxels of the 9.4 um scan
        layers[:, a : a + 60, b : b + 250] = nd.map_coordinates(box, (i - lo).T, order=1, output="f4").reshape(q.shape[:3])

published = np.stack([tifffile.imread(f"{out}/published/{k}") for k in sorted(os.listdir(f"{out}/published"))])
write_layers(f"{out}/sharper", grey.like_published(layers, published, real)[0])
