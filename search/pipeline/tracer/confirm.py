"""Check a traced mesh against a second, independent trace that started somewhere else on it, and cut out what they dispute."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

K3 = np.ones((3, 3))


def normals(X):
    """Unit normals of a tifxyz grid (nan at holes and edges)."""
    Y = np.where((X > 0).all(-1)[..., None], X, np.nan)
    N = np.cross(np.gradient(Y, axis=0), np.gradient(Y, axis=1))
    return N / np.linalg.norm(N, axis=-1, keepdims=True)


def offsets(A, X, side=18.0, reach=60.0):
    """Height of every node of X over the surface of mesh A, in voxels (nan where A has no surface within `side` voxels sideways)."""
    N = normals(A)
    m = (A > 0).all(-1) & np.isfinite(N).all(-1)
    P, N = A[m], N[m]
    ok = (X > 0).all(-1)
    q = X[ok]
    d, i = cKDTree(P).query(q, k=8, distance_upper_bound=reach)
    h, best = np.full(len(q), np.nan), np.full(len(q), side)
    for c in range(8):
        f = np.isfinite(d[:, c])
        v = q[f] - P[i[f, c]]
        e = (v * N[i[f, c]]).sum(-1)
        t = np.sqrt(np.maximum((v**2).sum(-1) - e**2, 0))
        b = t < best[f]
        j = np.where(f)[0][b]
        h[j] = e[b]
        best[j] = t[b]
    out = np.full(ok.shape, np.nan)
    out[ok] = h
    return out


def corners(X, n=2, K=9, margin=3):
    """Start patches for the second trace: K x K windows fully inside the mesh, far from its middle and from each other."""
    ok = (X > 0).all(-1)
    c = np.argwhere(ndimage.uniform_filter(ok.astype(float), K + 2 * margin) > 0.999)
    pts, out, h = [np.argwhere(ok).mean(0)], [], K // 2
    for _ in range(n):
        if not len(c):
            break
        k = c[np.min([np.linalg.norm(c - p, axis=1) for p in pts], 0).argmax()]
        pts.append(k)
        out.append(X[k[0] - h : k[0] + h + 1, k[1] - h : k[1] + h + 1].copy())
    return out


def verdict(X, retraces, least=60):
    """Compare a mesh with its retraces. Returns (confirmed, disputed) masks on X's grid. A node is confirmed when a retrace passes
    within 4 voxels, and disputed when retraces only pass further off. Disputed specks under `least` nodes are ignored.
    """
    ok = (X > 0).all(-1)
    yes, no = np.zeros(ok.shape, bool), np.zeros(ok.shape, bool)
    for Y in retraces:
        h = np.abs(offsets(Y, X))
        yes |= h < 4
        no |= h >= 4
    no &= ~yes
    lab, n = ndimage.label(ndimage.uniform_filter(no.astype(float), 3) > 0.5)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    return yes & ok, (size[lab] >= least) & ok
