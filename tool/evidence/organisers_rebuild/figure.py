"""One layer of a PHerc1203 sheet on every version, side by side, whole and enlarged.   python figure.py OUT MESH picture.jpg"""
import json
import os
import sys

import cv2
import numpy as np
import tifffile
from scipy import ndimage as nd

from sheet import points
import remote

out, mesh, picture = sys.argv[1:4]
at, real = points(out, mesh)
mid = len(at) // 2
fit = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "1203_published_to_2.4um.json")))
q = (at[mid].astype("f8")[..., ::-1] @ np.array(fit["matrix_zyx"]).T + np.array(fit["offset_zyx"]) - 0.5) / 2
sharp, volume = np.zeros(real.shape, "f4"), remote.PublishedVolume("PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr", 1)
for i in range(0, real.shape[0], 200):
    for j in range(0, real.shape[1], 200):
        p = q[i : i + 200, j : j + 200]
        lo, hi = np.floor(p.min((0, 1))).astype(int) - 5, np.ceil(p.max((0, 1))).astype(int) + 6
        sharp[i : i + 200, j : j + 200] = nd.map_coordinates(nd.gaussian_filter(volume.box(lo, hi).astype("f4"), 0.68), np.moveaxis(p - lo, -1, 0), order=1)
versions = [("Published volume", tifffile.imread(f"{out}/published/{mid:02d}.tif")), ("Organisers' rebuilt volume", np.load(f"{out}/theirs.npy")[mid].astype("f4")),
            ("Rebuilt by this tool", tifffile.imread(f"{out}/{mid:02d}.tif")), ("2.4 um scan at 9.4 um", sharp)]
h, w = min(real.shape[0], 700), min(real.shape[1], 700)
top, left = (real.shape[0] - h) // 2, (real.shape[1] - w) // 2
Z = 233  # the enlarged square, three times
page = np.full((2 * w + 150 + 72, 4 * (w + 24) + 24, 3), 22, np.uint8)
write = lambda t, x, y, size=0.85: cv2.putText(page, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (235, 235, 235), 2, cv2.LINE_AA)
for k, (title, a) in enumerate(versions):
    a = (a * real)[top : top + h, left : left + w].astype("f4")
    lo, hi = np.percentile(a[a > 0], [0.5, 99.5])
    a = np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype("u1")
    x = 24 + k * (w + 24)
    write(title, x, 40, 0.95)
    page[56 : 56 + h, x : x + w] = a[..., None]
    c = np.s_[(h - Z) // 2 : (h - Z) // 2 + Z, (w - Z) // 2 : (w - Z) // 2 + Z]
    page[56 + h + 16 : 56 + h + 16 + 3 * Z, x : x + 3 * Z] = cv2.resize(a[c], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)[..., None]
    cv2.rectangle(page, (x + (w - Z) // 2, 56 + (h - Z) // 2), (x + (w + Z) // 2, 56 + (h + Z) // 2), (60, 180, 255), 2)
y, cm = 56 + h + 16 + 3 * Z + 14, round(10000 / 9.362)
cv2.rectangle(page, (24, y), (24 + cm, y + 10), (245, 245, 245), -1)
write("1 cm (top row); 1/3 cm (bottom row, the orange square three times larger)", 38 + cm, y + 16)
write("PHerc1203, published sheet 20251005230830031, one layer. Volumes: 20250820131727 (published), 20261223201356 (organisers' vc_tomography), 20260319130212 (2.4 um). Scans: Vesuvius Challenge, CC BY-NC 4.0.", 24, y + 58)
cv2.imwrite(picture, page, [cv2.IMWRITE_JPEG_QUALITY, 92])
