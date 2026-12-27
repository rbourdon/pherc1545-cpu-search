"""Find where a scroll's published volume lies in the rebuilt frame, and write it into the geometry file.

    python locate.py ../geometry/PHerc1203.npz --sheet MESH_FOLDER [--heights 4000 9000 14000] [--guess DZ DY DX SLOPE]

Small blocks round points of a traced sheet are rebuilt from the frames and looked for in the published volume. At least two
heights far apart are needed, because the two frames drift against each other along the scroll by about 0.3 %.
--guess: published minus rebuilt (z, y, x), and the drift per voxel of z; by default the axes are taken as the same place
and the drift as 0.27 %, as in the three scrolls measured so far."""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import backproject
import remote
import surface
from pack import published_to_rebuilt

DEPTH, SIDE = 32, 72  # size of a block


def find(block, field):
    """Best place of a small block inside a larger field: shift from the middle, the match, and the best match elsewhere."""
    g = nd.gaussian_filter(block, 1.2)
    g -= g.mean()
    g /= np.sqrt((g * g).sum())
    s, d = field.shape, block.shape
    template, ones = np.zeros(s, "f4"), np.zeros(s, "f4")
    template[: d[0], : d[1], : d[2]], ones[: d[0], : d[1], : d[2]] = g, 1
    ft, back = np.fft.rfftn, lambda q: np.fft.irfftn(q, s, axes=(0, 1, 2))
    f, c = ft(field), np.conj(ft(ones))
    mean = back(f * c)
    spread = np.maximum(back(ft(field * field) * c) - mean * mean / g.size, g.size * 4.0)
    room = [a - b + 1 for a, b in zip(s, d)]
    match = (back(f * np.conj(ft(template))) / np.sqrt(spread))[: room[0], : room[1], : room[2]]
    k = np.array(np.unravel_index(match.argmax(), match.shape))
    others = match.copy()
    others[tuple(slice(max(0, a - 6), a + 7) for a in k)] = -1
    shift = []
    for axis in range(3):  # between voxels: a parabola through the best place and its neighbours
        step = np.eye(3, dtype=int)[axis]
        low, mid, high = (match[tuple(np.clip(k + step * j, 0, np.array(match.shape) - 1))] for j in (-1, 0, 1))
        shift.append(k[axis] - (room[axis] - 1) // 2 + (low - high) / (2 * (low - 2 * mid + high) - 1e-9))
    return np.array(shift), float(match.max()), float(others.max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("geometry")
    p.add_argument("--sheet", required=True, help="tifxyz folder in voxels of the published volume; only used to pick places inside the papyrus")
    p.add_argument("--heights", nargs="+", type=float, help="published z of the places; default: three spread over the sheet")
    p.add_argument("--places", type=int, default=4, help="places at each height")
    p.add_argument("--guess", nargs=4, type=float, metavar=("DZ", "DY", "DX", "SLOPE"))
    p.add_argument("--reach", nargs=2, type=int, default=(40, 24), help="how far to look, in voxels along z and across")
    a = p.parse_args()
    scan = backproject.Scan(a.geometry)
    volume = remote.PublishedVolume(scan.info["published_volume"])
    guess = a.guess or (0, volume.shape[1] / 2, volume.shape[2] / 2, -0.0027)  # the table of these scans rises about 0.27 % too far
    grid, ok, _ = surface.load(a.sheet)
    points = grid[ok]
    heights = a.heights or np.quantile(points[:, 2], (0.05, 0.5, 0.95))
    zz, yy, xx = (g - n // 2 for g, n in zip(np.meshgrid(np.arange(DEPTH), np.arange(SIDE), np.arange(SIDE), indexing="ij"), (DEPTH, SIDE, SIDE)))
    rows, reach = [], np.array([a.reach[0], a.reach[1], a.reach[1]])
    for height in heights:
        near = points[np.argsort(abs(points[:, 2] - height))[: max(400, a.places)]]
        near = near[np.argsort(near[:, 0])][np.linspace(0, len(near) - 1, a.places).astype(int)]
        middle = round(float(np.median(near[:, 2])))
        drift = guess[3] * middle + guess[0]  # published minus rebuilt along z
        x = np.stack([xx + c[0].round() - guess[2] for c in near])
        y = np.stack([yy + c[1].round() - guess[1] for c in near])
        z = np.broadcast_to(zz + middle - drift, x.shape)
        order = np.argsort(z.ravel(), kind="stable")
        halves = np.empty((2, x.size), "f4")
        halves[:, order] = scan.rebuild(x.ravel()[order], y.ravel()[order], z.ravel()[order], log=lambda *q, **k: None)
        halves = halves.reshape(2, *x.shape)
        for i, c in enumerate(near.round().astype(int)):
            lo = np.array([middle, c[1], c[0]]) - np.array([DEPTH, SIDE, SIDE]) // 2 - reach
            field = volume.box(lo, lo + np.array([DEPTH, SIDE, SIDE]) + 2 * reach).astype("f4")
            shift, best, other = find(halves[:, i].sum(0), field)
            print(f"x {c[0]} y {c[1]} z {middle}: moved (z, y, x) {shift.round(2)}, match {best:.2f}, next best place {other:.2f}", flush=True)
            if best > other + 0.1:
                rows.append((c[0], c[1], middle, middle - drift, shift[0] + drift, shift[1] + guess[1], shift[2] + guess[2], best))
    if len(rows) < 4:
        sys.exit("too few places found; give a better --guess or a wider --reach")
    # published minus rebuilt in x and y holds the axis place too, so the matrix gives x and y from the axis
    matrix, used = published_to_rebuilt(np.array(rows), 0)
    left = np.array([matrix @ np.r_[r[:3], 1] - [r[0] - r[6], r[1] - r[5], r[2] - r[4]] for r in used])
    print("what the fit leaves, voxels (x, y, z):", np.abs(left).mean(0).round(2))
    data = dict(np.load(a.geometry))
    info = scan.info | {"published_to_rebuilt": matrix.tolist(), "matched_places": [[round(float(v), 3) for v in r] for r in used], "notes": ""}
    np.savez_compressed(a.geometry, **(data | {"info": json.dumps(info)}))


if __name__ == "__main__":
    main()
