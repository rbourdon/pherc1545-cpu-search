"""Does a mesh cover the same papyrus twice? Works on any tifxyz mesh.

  python -I doubles.py MESH_FOLDER [MESH_FOLDER ...]

Prints how many nodes share their place in the scan with a node far away on the map, and where they are. Nodes on the next
wrap don't count: a pair has to be less than 4.5 voxels apart in height.
"""

import os
import sys

import numpy as np
import tifffile
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import confirm


def doubled(X, near=14, apart=8, height=4.5):
    """Mask of the nodes that lie at the same place in the scan as a node more than `apart` rows or columns away."""
    ok = np.isfinite(X).all(-1) & (X > 0).all(-1)
    out = np.zeros(ok.shape, bool)
    at, P = np.argwhere(ok), X[ok]
    if len(P) < 2:
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        N = np.nan_to_num(confirm.normals(np.where(ok[..., None], X, -1)))[ok]
    a, b = cKDTree(P).query_pairs(near, output_type="ndarray").T
    far = np.abs(at[a] - at[b]).max(1) > apart
    same = np.abs(((P[a] - P[b]) * N[a]).sum(1)) < height
    hit = np.unique(np.concatenate([a[far & same], b[far & same]]))
    out[tuple(at[hit].T)] = True
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        X = np.stack([tifffile.imread(f"{d}/{c}.tif") for c in "xyz"], -1).astype(float)
        m = doubled(X)
        n = int((np.isfinite(X).all(-1) & (X > 0).all(-1)).sum())
        line = f"{d}: {m.sum()} of {n} nodes doubled"
        if m.any():
            r, c = np.nonzero(m)
            lo, hi = X[m].min(0).round().astype(int), X[m].max(0).round().astype(int)
            line += f", rows {r.min()}-{r.max()} cols {c.min()}-{c.max()}"
            line += ", " + " ".join(f"{k} {a}-{b}" for k, a, b in zip("xyz", lo, hi))
        print(line)
