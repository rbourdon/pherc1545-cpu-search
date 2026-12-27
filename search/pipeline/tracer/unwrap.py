"""Find which parts of a traced grid slipped to another sheet: integer labels per node by minimum cuts (2D phase unwrapping)."""

import math

import numpy as np

CC = 4.0  # weight of a visible clash
from numba import njit
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


@njit(cache=True)
def edges(P, N, S, C, Q, tol, reach):
    """Pairs of nearby known nodes: (a, b, delta, cost). delta is the sheet offset seen between them (0 = same sheet)."""
    H, W = S.shape
    idx = np.full((H, W), -1, np.int64)
    n = 0
    for i in range(H):
        for j in range(W):
            if S[i, j] == 1:
                idx[i, j] = n
                n += 1
    out = []
    for i in range(H):
        for j in range(W):
            if S[i, j] != 1:
                continue
            for di in range(0, reach + 1):
                for dj in range(-reach, reach + 1):
                    if di == 0 and dj <= 0:
                        continue
                    a = i + di
                    b = j + dj
                    if a >= H or b < 0 or b >= W or S[a, b] != 1:
                        continue
                    near = di <= 1 and abs(dj) <= 1
                    if not near:  # only pairs that face each other across a gap
                        sj = 1 if dj > 0 else (-1 if dj < 0 else 0)
                        if (
                            S[i + di // 2, j + int(dj / 2)] == 1
                            or S[i + (di + 1) // 2, j + sj * ((abs(dj) + 1) // 2)] == 1
                        ):
                            continue
                    e = P[a, b] - P[i, j]
                    m = N[a, b] + N[i, j]
                    m /= math.sqrt(m @ m) + 1e-9
                    h = e @ m
                    if abs(h) > tol * (1.0 if near else 1.2):
                        dl = 1.0 if abs(h) < 16 else 2.0
                        out.append(
                            (
                                float(idx[i, j]),
                                float(idx[a, b]),
                                dl if h > 0 else -dl,
                                CC * (3.0 if near else 1.5),
                                1.0 if near else 0.0,
                            )
                        )
                    elif near:
                        q = min(C[i, j], C[a, b])
                        s = min(Q[i, j, 2], Q[a, b, 2])
                        c = -math.log(1.0 - q + 0.003) * (0.3 + 0.7 * s)
                        if di + abs(dj) == 2:
                            c *= 0.5
                        out.append((float(idx[i, j]), float(idx[a, b]), 0.0, max(c, 0.05), 1.0))
                    else:
                        out.append((float(idx[i, j]), float(idx[a, b]), 0.0, 0.7, 0.0))
    return idx, np.array(out)


def labels(idx, E, fixed, lmax=4, rounds=12):
    """Minimise sum cost * |l_b - l_a - delta| over integer labels, with the fixed nodes at 0."""
    n = int(idx.max()) + 1
    a, b = E[:, 0].astype(int), E[:, 1].astype(int)
    d = E[:, 2]
    c = np.round(E[:, 3] * 100).astype(np.int64)
    l = np.zeros(n)
    INF = 10**8

    def energy(l):
        return float((c * np.abs(l[b] - l[a] - d)).sum())

    cur = energy(l)
    fail = 0
    for r in range(rounds * 2):
        s = 1 if r % 2 == 0 else -1
        x = l[b] - l[a] - d  # moves l -> l + s * y, y in {0, 1}
        e00 = c * np.abs(x)
        e01 = c * np.abs(x + s)
        e10 = c * np.abs(x - s)  # y_a y_b = 00/11, 01, 10
        # E(ya, yb) = e00 + ya*(e10 - e00) + yb*(e00 - e10) + (1 - ya)*yb*(e01 + e10 - 2 e00)
        un = np.zeros(n, np.int64)
        np.add.at(un, a, (e10 - e00).astype(np.int64))
        np.add.at(un, b, (e00 - e10).astype(np.int64))
        pair = (e01 + e10 - 2 * e00).astype(np.int64)
        un[fixed] = INF // 4
        sN, tN = n, n + 1
        i = np.arange(n)
        pos = un > 0
        # y = 1 is the source side: paying un > 0 when y = 1 is an edge to the sink; pairwise cost when b is on the source side and a is not
        rows = np.concatenate([i[pos], np.full((~pos).sum(), sN), b])
        cols = np.concatenate([np.full(pos.sum(), tN), i[~pos], a])
        cap = np.concatenate([un[pos], -un[~pos], pair])
        k = cap > 0
        G = coo_matrix((np.minimum(cap[k], INF), (rows[k], cols[k])), shape=(n + 2, n + 2)).tocsr().astype(np.int32)
        f = maximum_flow(G, sN, tN).flow
        R = G - f
        R.data = np.where(R.data > 0, R.data, 0)
        R.eliminate_zeros()
        reach = breadth_first_order(R, sN, return_predecessors=False)
        y = np.zeros(n + 2, bool)
        y[reach] = True
        nl = np.clip(l + s * y[:n], -lmax, lmax)
        e = energy(nl)
        if e < cur - 0.5:
            l = nl
            cur = e
            fail = 0
        else:
            fail += 1
        if fail >= 2:
            break
    return l, cur


def split(g, seed_mask, tol=4.5, far=25):
    """Label map (0 = the seed's sheet), 99 where there is no node; and the number of clashing pairs before and after.
    Areas further than `far` nodes from any clash move as one block, which keeps the cuts fast on large grids."""
    idx, E = edges(g["P"], g["N"], g["S"], g["C"], g["Q"], tol, 2)
    known = idx >= 0
    L = np.full(idx.shape, 99)
    a, b = E[:, 0].astype(int), E[:, 1].astype(int)
    hot = E[:, 2] != 0
    c0 = int(hot.sum())
    if not c0:
        L[known] = 0
        return L, 0, 0
    flat = np.zeros(int(idx.max()) + 1, bool)
    flat[a[hot]] = True
    flat[b[hot]] = True
    m = np.zeros(idx.shape, bool)
    m[known] = flat[idx[known]]
    blk, k = ndimage.label(known & (ndimage.distance_transform_cdt(~m) > far))
    new = np.where(blk > 0, blk - 1, -1)
    rest = known & (blk == 0)
    new[rest] = k + np.arange(rest.sum())
    to = np.empty(len(flat), int)
    to[idx[known]] = new[known]
    F = E.copy()
    F[:, 0] = to[a]
    F[:, 1] = to[b]
    F = F[F[:, 0] != F[:, 1]]
    l, cur = labels(np.array([k + rest.sum() - 1]), F, np.unique(to[idx[seed_mask]]))
    L[known] = l[new[known]]
    q = l[to]
    return L, c0, int((np.abs(q[b] - q[a] - E[:, 2]) > 0).sum())
