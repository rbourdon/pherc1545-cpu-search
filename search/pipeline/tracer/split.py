"""Cut a traced grid at weak necks. A piece stays with the main body only if the links between them are strong together
(minimum cut). Places where the surface map shows a sheet branching off (a Y-junction) weaken the links there."""

import math

import numpy as np
from numba import njit, prange
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from kernels import MESH_STEP, STEP, vox

BRANCH_R = 20  # radius of the ball searched for a branch, voxels
K3 = np.ones((3, 3))
UNIT = 5.7  # strength of one clean node width: a straight link plus two half-weight diagonals


def strength(P, N, S, C, sup, br):
    """Links between neighbouring nodes, and how sure each is. Nodes on different sheets (more than 4.5 voxels apart) are not linked."""
    H, W = S.shape
    idx = np.full(S.shape, -1)
    k = S == 1
    idx[k] = np.arange(k.sum())
    q = C * (1 - 0.6 * np.clip(br / 0.4, 0, 1))
    A, B, V = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(0, H - di), slice(max(0, -dj), W - max(0, dj)))
        b = (slice(di, H), slice(max(0, dj), W + min(0, dj)))
        m = k[a] & k[b]
        n = N[a] + N[b]
        n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
        h = np.abs(((P[b] - P[a]) * n).sum(-1))
        m &= h < 4.5
        v = (
            -np.log(1 - np.minimum(np.minimum(q[a], q[b]), 1) + 0.003)
            * (0.3 + 0.7 * np.minimum(sup[a], sup[b]))
            * (0.5 if di and dj else 1.0)
        )
        A.append(idx[a][m])
        B.append(idx[b][m])
        V.append(v[m])
    return idx, np.concatenate(A), np.concatenate(B), np.maximum(np.concatenate(V), 0.05)


def main_body(P, N, S, C, sup, br, width=8.0, r=3, small=60):
    """Mask of the nodes tied to the biggest solid piece by links worth at least `width` clean node widths. Also a list (piece size, strength, kept)."""
    k = S == 1
    full = k | (ndimage.label(~k)[0] > 0) & ~ndimage.binary_opening(~k, np.ones((2, 2)))
    core = ndimage.binary_erosion(full, K3, r) & k
    lab, m = ndimage.label(core, K3)
    info = []
    if not m:
        return k, info
    size = ndimage.sum(core, lab, range(1, m + 1))
    order = [int(i) + 1 for i in np.argsort(-size) if size[i] >= small] or [int(size.argmax()) + 1]
    idx, a, b, v = strength(P, N, S, C, sup, br)
    if k.sum() > 6000:  # large grids: move 2 x 2 nodes together, which only makes the cut a little coarser
        i, j = np.nonzero(k)
        u = np.unique((i // 2) * S.shape[1] + j // 2, return_inverse=True)[1]
        a, b = u[a], u[b]
        m = a != b
        a, b, v = a[m], b[m], v[m]
        idx = np.full(S.shape, -1)
        idx[i, j] = u
        n = int(u.max()) + 1
    else:
        n = int(k.sum())
    s, t = n, n + 1
    cap = np.round(v * 100).astype(np.int64)
    body = lab == order[0]
    rest = order[1:]
    keep = None

    def flow(src, snk):
        i, j = np.unique(idx[src & k]), np.unique(idx[snk & k])
        j = np.setdiff1d(j, i)
        big = 10**8
        G = (
            coo_matrix(
                (
                    np.concatenate([cap, cap, np.full(len(i) + len(j), big)]),
                    (np.concatenate([a, b, np.full(len(i), s), j]), np.concatenate([b, a, i, np.full(len(j), t)])),
                ),
                shape=(n + 2, n + 2),
            )
            .tocsr()
            .astype(np.int32)
        )
        f = maximum_flow(G, s, t)
        R = G - f.flow
        R.data = np.where(R.data > 0, R.data, 0)
        R.eliminate_zeros()
        y = np.zeros(n + 2, bool)
        y[breadth_first_order(R, s, return_predecessors=False)] = True
        return f.flow_value / 100 / UNIT, y[:n]

    again = True
    F = {}
    while again:
        again = False
        for l in list(rest):
            w, _ = flow(body, lab == l)
            F[l] = w
            if w >= width:
                body |= lab == l
                rest.remove(l)
                info.append((int(size[l - 1]), round(w, 1), 1))
                again = True
    if rest:
        w, y = flow(body, np.isin(lab, rest))
        keep = np.zeros(S.shape, bool)
        keep[k] = y[idx[k]]
        info += [(int(size[l - 1]), round(F[l], 1), 0) for l in rest]
    else:
        keep = k
    L = ndimage.label(keep, K3)[0]
    keep = keep & (L == np.bincount(L[body & keep]).argmax())
    return keep, info


@njit(cache=True)
def branch(index, pool, p, n, R, h0, h1, box, stack):
    """Sheet voxels that hang on to the sheet at p but leave its plane: counts at heights h0..h1 below and above, over the count in the plane."""
    K = 2 * R + 1
    c0 = int(math.floor(p[0] + 0.5))
    c1 = int(math.floor(p[1] + 0.5))
    c2 = int(math.floor(p[2] + 0.5))
    box[:] = 0
    top = 0
    for a in range(-2, 3):
        for b in range(-2, 3):
            for c in range(-2, 3):
                if vox(index, pool, c0 + a, c1 + b, c2 + c) == 1:
                    box[a + R, b + R, c + R] = 1
                    stack[top] = ((a + R) * K + b + R) * K + c + R
                    top += 1
    lo = 0
    hi = 0
    pl = 0
    while top > 0:
        top -= 1
        v = stack[top]
        c = v % K
        b = (v // K) % K
        a = v // (K * K)
        da = a - R
        db = b - R
        dc = c - R
        h = (da + c0 - p[0]) * n[0] + (db + c1 - p[1]) * n[1] + (dc + c2 - p[2]) * n[2]
        if h <= -h0:
            lo += 1
        elif h >= h0:
            hi += 1
        else:
            pl += 1
        for k in range(6):
            x = a + (1 if k == 0 else -1 if k == 1 else 0)
            y = b + (1 if k == 2 else -1 if k == 3 else 0)
            z = c + (1 if k == 4 else -1 if k == 5 else 0)
            if x < 0 or y < 0 or z < 0 or x >= K or y >= K or z >= K or box[x, y, z]:
                continue
            box[x, y, z] = 1
            hh = (x - R + c0 - p[0]) * n[0] + (y - R + c1 - p[1]) * n[1] + (z - R + c2 - p[2]) * n[2]
            q = (x - R) ** 2 + (y - R) ** 2 + (z - R) ** 2
            if abs(hh) > h1 or q - hh * hh > R * R:
                continue
            if vox(index, pool, c0 + x - R, c1 + y - R, c2 + z - R) == 1:
                stack[top] = ((x * K) + y) * K + z
                top += 1
    return lo / max(pl, 1), hi / max(pl, 1), pl


@njit(cache=True, parallel=True)
def branch_map(index, pool, P, N, S, R, h0, h1):
    H, W = S.shape
    out = np.zeros((H, W, 3))
    K = 2 * R + 1
    for i in prange(H):
        box = np.empty((K, K, K), np.uint8)
        st = np.empty(K**3, np.int64)
        for j in range(W):
            if S[i, j] == 1:
                a, b, c = branch(index, pool, P[i, j], N[i, j], R, h0, h1, box, st)
                out[i, j, 0] = a
                out[i, j, 1] = b
                out[i, j, 2] = c
    return out


def pieces(vol, g, width=6.0, r=5, least=500):
    """Split the finished grid at weak necks. Returns masks, largest first. width, r and least count 20-voxel nodes."""
    f = round(MESH_STEP / STEP)
    width *= f
    r *= f
    least *= f * f
    S = g["S"].copy()
    B = branch_map(vol.index, vol.pool, g["P"], g["N"], S, BRANCH_R, 5.5, 14.0)[..., :2].max(-1)
    out = []
    while (S == 1).sum() >= least:
        k, _ = main_body(g["P"], g["N"], S, g["C"], g["Q"][..., 2], B, width, r)
        if k.sum() >= least:
            out.append(k)
        S[k] = 0
        if not k.any():
            break
    return sorted(out, key=lambda k: -k.sum())
