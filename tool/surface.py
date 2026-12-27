"""A traced sheet (a tifxyz folder): load it, bridge its holes, and lay out the points of the layers beside it."""
import json

import cv2
import numpy as np
import tifffile
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.linalg import spsolve


def load(folder):
    """The grid of (x, y, z) places, which of them are real, and how many voxels lie between two grid lines."""
    scale = json.load(open(f"{folder}/meta.json"))["scale"][0]
    xyz = np.stack([tifffile.imread(f"{folder}/{k}.tif").astype("f4") for k in "xyz"], -1)
    return xyz, (xyz > 0).all(-1), round(1 / scale)


def crop(xyz, ok, low, high):
    """The part of the grid with low <= (x, y, z) <= high, one grid line wider. Also the first row and column kept."""
    inside = ok & (xyz >= low).all(-1) & (xyz <= high).all(-1)
    if not inside.any():
        raise SystemExit("no point of this surface lies in the range you asked for")
    r, c = np.nonzero(inside)
    r0, r1, c0, c1 = max(r.min() - 1, 0), r.max() + 2, max(c.min() - 1, 0), c.max() + 2
    return xyz[r0:r1, c0:c1].copy(), ok[r0:r1, c0:c1].copy(), (int(r0), int(c0))


def bridge(xyz, ok, reach=5):
    """Fill holes and narrow gaps of the grid with the smoothest surface through their edges.

    Ink readers change their picture within about a millimetre of a black hole, so holes are rebuilt like the rest and
    marked in the mask instead. Returns the filled grid and which places can be used now."""
    pad = reach + 1
    use = nd.binary_closing(np.pad(ok, pad), nd.generate_binary_structure(2, 1), iterations=reach)[pad:-pad, pad:-pad]
    use = nd.binary_fill_holes(use | ok)
    new = use & ~ok
    if new.any():
        h, w = ok.shape
        near = nd.binary_dilation(new, iterations=4) & use
        number = -np.ones((h, w), int)
        number[near] = np.arange(near.sum())
        rows, cols, vals, n = [], [], [], 0

        def bending(corners, weights):  # one equation per place where all corners exist: their weighted sum is 0
            nonlocal n
            good = np.logical_and.reduce([c >= 0 for c in corners])
            e = np.arange(n, n + good.sum())
            for c, v in zip(corners, weights):
                rows.append(e), cols.append(c[good]), vals.append(np.full(len(e), float(v)))
            n += len(e)

        for dy, dx in ((0, 1), (1, 0)):
            bending([number[: h - 2 * dy, : w - 2 * dx], number[dy : h - dy, dx : w - dx], number[2 * dy :, 2 * dx :]], (1, -2, 1))
        bending([number[:-1, :-1], number[:-1, 1:], number[1:, :-1], number[1:, 1:]], np.array([1, -1, -1, 1]) * 2**0.5)
        g = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, near.sum()))
        free = new[near]
        gf, gk = g[:, np.nonzero(free)[0]], g[:, np.nonzero(~free)[0]]
        normal = (gf.T @ gf + 1e-9 * sparse.eye(free.sum())).tocsc()
        xyz[new] = np.stack([spsolve(normal, -gf.T @ (gk @ xyz[near][~free][:, i].astype(float))) for i in range(3)], -1)
    if not use.all():  # places outside take their nearest neighbour's position, so that no pixel near an edge is lost
        near = nd.distance_transform_edt(~use, return_distances=False, return_indices=True)
        xyz = xyz[tuple(near)]
    return xyz, use


def points(xyz, real, use, step, layers, low, high):
    """Every pixel of every layer: positions [layer, row, column, (x, y, z)], one voxel apart along the page and in depth.

    The middle layer lies on the surface and layer numbers rise along cross(column step, row step). Returns the points, the mask of pixels to rebuild, the mask of pixels the mesh really covers,
    and the first row and column kept."""
    h, w = (xyz.shape[0] - 1) * step + 1, (xyz.shape[1] - 1) * step + 1
    at = np.meshgrid(np.arange(h) / step, np.arange(w) / step, indexing="ij")
    more = 2  # grid lines carried on straight past the edge, so that smoothing doesn't pull the outermost pixels inwards
    wide = np.pad(xyz, ((more, more), (more, more), (0, 0)), mode="reflect", reflect_type="odd")
    big = np.meshgrid(np.arange(h + 2 * more * step) / step, np.arange(w + 2 * more * step) / step, indexing="ij")
    p = np.stack([nd.map_coordinates(wide[..., k], big, order=1).astype("f4") for k in range(3)], -1)
    p = np.stack([cv2.GaussianBlur(p[..., k], (0, 0), step / 2) for k in range(3)], -1)[more * step : -more * step, more * step : -more * step]
    mask = nd.map_coordinates(use.astype("f4"), at, order=1) > 0.99
    real = nd.map_coordinates(real.astype("f4"), at, order=1) > 0.99
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    mask &= (p >= low).all(-1) & (p <= high).all(-1)
    q = p[None] + n[None] * (np.arange(layers) - layers // 2)[:, None, None, None].astype("f4")
    i, j = np.nonzero(mask)
    s = np.s_[i.min() : i.max() + 1, j.min() : j.max() + 1]
    return q[(slice(None),) + s], mask[s], (real & mask)[s], (int(i.min()), int(j.min()))
