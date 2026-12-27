"""How well does each version of a sheet's layers agree with the scroll's 2.4 um scan, fine detail by fine detail?

    python agreement.py OUT MESH NAME=LAYERS [NAME=LAYERS ...]

LAYERS: a folder of 00.tif ... or a .npy file, on the points of rebuild_sheet.py's folder OUT. The sheet is cut into squares of
128 pixels (1.2 mm). In each square every version is first laid on the 2.4 um scan by its own best shift, in depth too, so that
no version loses for lying a little off. Then the square is split into fine and coarse detail (Fourier ring correlation over the
17 middle layers): 1 means the same detail as in the sharper scan, 0 means none of it."""
import json
import os
import sys

import cv2
import numpy as np
import tifffile
from scipy import ndimage as nd

from sheet import points
import remote
from locate import find

SHARP = "PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr"  # level 1 has voxels of 4.8 um
SIDE, DEEP, REACH, LAYERS = 128, 5, 10, 8  # square, how far to look in depth and along the page, middle layers used on each side
out, mesh = sys.argv[1:3]
versions = dict(v.split("=") for v in sys.argv[3:])
load = lambda f: np.load(f).astype("f4") if f.endswith(".npy") else np.stack([tifffile.imread(f"{f}/{k}") for k in sorted(os.listdir(f)) if k[:-4].isdigit()]).astype("f4")
versions = {k: load(f) for k, f in versions.items()}
at, real = points(out, mesh)
fit = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "1203_published_to_2.4um.json")))
turn, move = np.array(fit["matrix_zyx"]), np.array(fit["offset_zyx"])
sharp, mid = remote.PublishedVolume(SHARP, 1), len(at) // 2
window = np.outer(np.hanning(SIDE), np.hanning(SIDE)).astype("f4")
freq = np.fft.fftfreq(SIDE)
ring = np.minimum((np.hypot(freq[:, None], freq) / 0.05).astype(int), 13)
rings = lambda v: np.stack([np.bincount(ring.ravel(), layer.ravel(), 14) for layer in v]).sum(0)
total = {k: np.zeros((3, 14)) for k in versions}
squares = []
for i in range(REACH + 2, real.shape[0] - SIDE - REACH - 1, SIDE // 2):
    for j in range(REACH + 2, real.shape[1] - SIDE - REACH - 1, SIDE // 2):
        s = np.s_[i - REACH : i + SIDE + REACH, j - REACH : j + SIDE + REACH]
        if real[s].mean() < 0.999:
            continue
        # the 2.4 um scan on this square, wider than needed, at any place (layer, row, column)
        base = at[mid][s].astype("f8")
        rise = (at[-1][s] - at[0][s]).astype("f8") / (len(at) - 1)
        corners = np.stack([base + rise * d for d in (-mid - DEEP - 1, mid + DEEP + 1)])[..., ::-1] @ turn.T + move
        corners = (corners - 0.5) / 2
        lo, hi = np.floor(corners.min((0, 1, 2))).astype(int) - 6, np.ceil(corners.max((0, 1, 2))).astype(int) + 7
        box = sharp.box(lo, hi).astype("f4")
        if (box == 0).mean() > 0.3:
            continue
        smooth = nd.gaussian_filter(box, 0.68)  # 0.35 voxels of the 9.4 um scan, against false detail from the coarser steps

        def look(depth, row, col):
            """The sharper scan at these layers (from the middle), rows and columns of the square."""
            grid = np.stack(np.meshgrid(row + REACH, col + REACH, indexing="ij"))
            p, r = (np.stack([nd.map_coordinates(a[..., k], grid, order=1) for k in range(3)], -1) for a in (base, rise))
            q = (p[None] + r[None] * np.asarray(depth, float)[:, None, None, None])[..., ::-1] @ turn.T + move
            return nd.map_coordinates(smooth, np.moveaxis((q - 0.5) / 2 - lo, -1, 0), order=1, output="f4")

        field = look(np.arange(-mid - DEEP, mid + DEEP + 1), np.arange(-REACH, SIDE + REACH - 0.5), np.arange(-REACH, SIDE + REACH - 0.5))
        note = {}
        for name, v in versions.items():
            part = v[:, i : i + SIDE, j : j + SIDE]
            shift, best, other = find(part, field)
            depth = np.arange(-LAYERS, LAYERS + 1)
            fine = look(depth + shift[0], np.arange(2 * SIDE) / 2 + shift[1], np.arange(2 * SIDE) / 2 + shift[2])
            k = np.r_[0 : SIDE // 2, 2 * SIDE - SIDE // 2 : 2 * SIDE]
            fine = np.fft.ifft2(np.fft.fft2(fine)[:, k][:, :, k]).real / 4  # only detail that a 9.4 um grid can hold
            a = part[mid - LAYERS : mid + LAYERS + 1]
            fa, fb = (np.fft.fft2((q - q.mean((1, 2), keepdims=True)) * window) for q in (a, fine))
            total[name] += [rings((fa * fb.conj()).real), rings(abs(fa) ** 2), rings(abs(fb) ** 2)]
            note[name] = [*(round(float(v), 2) for v in shift), round(best, 3)]
        squares.append((i, j, note))
        print(f"row {i} column {j}: shift (layer, row, column) and match", note, flush=True)
print(f"\n{len(squares)} squares of 1.2 mm, each half over the next")
centres = (np.arange(10) + 0.5) * 0.05
print("detail, cycles per voxel ", " ".join(f"{c:6.3f}" for c in centres))
print("size of a stripe, um     ", " ".join(f"{9.362 / 2 / c:6.0f}" for c in centres))
result = {}
for name, (xy, xx, yy) in total.items():
    r = (xy / np.sqrt(xx * yy))[:10]
    result[name] = r.round(4).tolist()
    print(f"{name:25s}", " ".join(f"{c:6.2f}" for c in r))
json.dump({"squares": len(squares), "cycles_per_voxel": centres.tolist(), "agreement": result}, open(f"{out}/agreement.json", "w"), indent=1)
