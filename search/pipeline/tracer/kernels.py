"""Kernels of the sheet tracer: follow one papyrus sheet together with its neighbours above and below.

The order of the sheets in a stack never changes, so when two lines in the surface map merge and split again, the
neighbours tell which is which. Every grid node keeps T[k], the offsets along its normal of 2K + 1 consecutive sheets
(T[K] = 0 is ours). A new node gets its offsets from a chain model over the sheets, solved exactly.

Grid state g (arrays of size x size nodes, positions in zyx voxels of the surface map):
  P position, N unit normal, S state (1 = known, 0 = empty, 2 = refused because it clashes), C confidence 0..1,
  T sheet offsets, Q diagnostics (0 confidence, 1 map value, 2 support by neighbours, 3 gap to the next sheet, 4 clash).
"""

import heapq
import math

import numpy as np
from numba import njit, prange
from scipy import ndimage

STEP = 10.0  # voxels between grid nodes. Meshes are written at 20, as the kit expects
MESH_STEP = 20
K = 4  # sheets followed on each side of ours
L = 2 * K + 1
M = 11  # largest shift from the predicted place, voxels
NU = 2 * M + 1
PR, PS = 4, 6.0  # radius (nodes) and variance of the window used to predict a new node
HP = 48  # half length of the profile along the normal, voxels
NP_ = 2 * HP + 1


def disc_offsets(r, step):
    o = np.arange(-(r // step) * step, r + 1, step)
    a, b = np.meshgrid(o, o)
    m = a**2 + b**2 <= r * r
    return np.stack([a[m], b[m]], -1).astype(np.float64)


@njit(cache=True, inline="always")
def vox(index, pool, z, y, x):
    zi = int(math.floor(z + 0.5))
    yi = int(math.floor(y + 0.5))
    xi = int(math.floor(x + 0.5))
    if zi < 0 or yi < 0 or xi < 0:
        return 0
    bz = zi >> 6
    by = yi >> 6
    bx = xi >> 6
    if bz >= index.shape[0] or by >= index.shape[1] or bx >= index.shape[2]:
        return 0
    k = index[bz, by, bx]
    if k <= 0:
        return -1 if k < 0 else 0
    return (pool[k, zi & 63, yi & 63, (xi & 63) >> 3] >> (xi & 7)) & 1


@njit(cache=True)
def frame(n, down):
    """Unit vectors (d, r) spanning the plane normal to n, d as close to down as possible."""
    d = down - n * (down @ n)
    d = d / (math.sqrt(d @ d) + 1e-12)
    r = np.array([d[1] * n[2] - d[2] * n[1], d[2] * n[0] - d[0] * n[2], d[0] * n[1] - d[1] * n[0]])
    return d, r


@njit(cache=True)
def profile(index, pool, p, n, d, r, disc, out):
    """Mean sheet occupancy over a disc in the tangent plane, at offsets -HP..HP along n. Returns the number of misses."""
    miss = 0
    m = len(disc)
    for k in range(NP_):
        o = k - HP
        s = 0
        for a in range(m):
            q0 = p[0] + o * n[0] + disc[a, 0] * d[0] + disc[a, 1] * r[0]
            q1 = p[1] + o * n[1] + disc[a, 0] * d[1] + disc[a, 1] * r[1]
            q2 = p[2] + o * n[2] + disc[a, 0] * d[2] + disc[a, 1] * r[2]
            v = vox(index, pool, q0, q1, q2)
            if v < 0:
                miss += 1
            else:
                s += v
        out[k] = s / m
    return miss


@njit(cache=True)
def tensor_normal(index, pool, p, R, step):
    """Dominant sheet normal in a ball round p, with its coherence."""
    T = np.zeros((3, 3))
    g = np.zeros(3)
    h = 1.5
    for a in range(-R, R + 1, step):
        for b in range(-R, R + 1, step):
            for c in range(-R, R + 1, step):
                if a * a + b * b + c * c > R * R:
                    continue
                z = p[0] + a
                y = p[1] + b
                x = p[2] + c
                g[0] = vox(index, pool, z + h, y, x) - vox(index, pool, z - h, y, x)
                g[1] = vox(index, pool, z, y + h, x) - vox(index, pool, z, y - h, x)
                g[2] = vox(index, pool, z, y, x + h) - vox(index, pool, z, y, x - h)
                for i in range(3):
                    for j in range(3):
                        T[i, j] += g[i] * g[j]
    w, v = np.linalg.eigh(T)
    return v[:, 2].copy(), (w[2] - w[1]) / (w.sum() + 1e-9)


# Weights, chosen by self-consistency on unread scrolls: 0 a neighbour sits on a line, 1 our path along the line,
# 2-3 scale and weight of the prior, 4-5 scale and weight of moving together with the next sheet, 6 a line between two
# sheets that nobody explains (per voxel), 7 sheets squeezed together, 8 we sit on a line, 9 few known neighbours,
# 10 the neighbours' paths along their lines
WT = np.array([2, 1, 2, 0.6, 3, 0.6, 0.2, 0.5, 1.5, 0.02, 0.6])
DISC = disc_offsets(6, 3)


@njit(cache=True)
def chain(B, pred, sup, wt, marg, pos, fw, bw):
    """Marginals of each sheet's shift from its predicted offset. B is the sheet map along the normal. Returns the confidence in our own sheet's place."""
    cum = np.zeros(NP_ + 1)
    for x in range(NP_):
        cum[x + 1] = cum[x] + B[x]
    base = np.empty(L, np.int64)
    for k in range(L):
        base[k] = int(math.floor(pred[k] + 0.5))
    phi = np.empty((L, NU))
    cpl = np.empty(2 * NU)
    for d in range(2 * NU):
        cpl[d] = math.exp(-wt[5] * math.log(1 + (d / wt[4]) ** 2))
    for k in range(L):
        for a in range(NU):
            u = a - M
            x = HP + base[k] + u
            e = -wt[3] * math.log(1 + ((base[k] + u - pred[k]) / wt[2]) ** 2)
            if 1 <= x < NP_ - 1:
                o = max(B[x], 0.5 * (B[x - 1] + B[x + 1]))
                if k == K:
                    e += wt[8] * o - wt[1] * sup[k, a]
                else:
                    e += wt[0] * o - wt[10] * sup[k, a]
            else:
                e += wt[0] * 0.3 - wt[10] * sup[k, a]  # outside the window: no evidence either way
            phi[k, a] = math.exp(e)
    psi = np.empty((L, NU, NU))
    for k in range(1, L):
        g0 = base[k] - base[k - 1]
        for a in range(NU):
            for b in range(NU):
                g = g0 + b - a
                v = cpl[abs(a - b)]
                if g < 2:
                    v *= 1e-6
                elif g < 5:
                    v *= math.exp(-wt[7] * (5 - g) / 3)
                lo = HP + base[k - 1] + a - M + 4
                hi = HP + base[k] + b - M - 3
                lo = min(max(lo, 0), NP_)
                hi = min(max(hi, 0), NP_)
                if hi > lo:
                    un = cum[hi] - cum[lo]
                    if un > 0.5:
                        v *= math.exp(-wt[6] * min(un, 8.0))
                psi[k, a, b] = v
    fw[0] = phi[0] / phi[0].sum()
    for k in range(1, L):
        s = 0.0
        for b in range(NU):
            t = 0.0
            for a in range(NU):
                t += fw[k - 1, a] * psi[k, a, b]
            fw[k, b] = t * phi[k, b]
            s += fw[k, b]
        fw[k] /= s
    bw[L - 1] = 1.0
    for k in range(L - 2, -1, -1):
        s = 0.0
        for a in range(NU):
            t = 0.0
            for b in range(NU):
                t += psi[k + 1, a, b] * phi[k + 1, b] * bw[k + 1, b]
            bw[k, a] = t
            s += t
        bw[k] /= s
    for k in range(L):
        s = 0.0
        for a in range(NU):
            marg[k, a] = fw[k, a] * bw[k, a]
            s += marg[k, a]
        b = 0
        for a in range(NU):
            marg[k, a] /= s
            if marg[k, a] > marg[k, b]:
                b = a
        m0 = 0.0
        m1 = 0.0
        for a in range(max(b - 2, 0), min(b + 3, NU)):
            m0 += marg[k, a]
            m1 += marg[k, a] * (a - M)
        pos[k] = base[k] + m1 / m0
        if k == K:
            conf = m0
    for k in range(1, L):
        pos[k] = max(pos[k], pos[k - 1] + 2.0)
    return conf


@njit(cache=True)
def tangents(P, N, S, i, j, down):
    """Grid directions at a known node: d along +i, r = cross(d, n) along +j."""
    H, Wd = S.shape
    n = N[i, j]
    a = np.zeros(3)
    b = np.zeros(3)
    na = 0
    nb = 0
    for k in (1, 2):
        if i + k < H and S[i + k, j] == 1:
            a += (P[i + k, j] - P[i, j]) / k
            na += 1
        if i - k >= 0 and S[i - k, j] == 1:
            a -= (P[i - k, j] - P[i, j]) / k
            na += 1
        if j + k < Wd and S[i, j + k] == 1:
            b += (P[i, j + k] - P[i, j]) / k
            nb += 1
        if j - k >= 0 and S[i, j - k] == 1:
            b -= (P[i, j - k] - P[i, j]) / k
            nb += 1
    a = a - n * (a @ n)
    b = b - n * (b @ n)
    la = math.sqrt(a @ a)
    lb = math.sqrt(b @ b)
    d = np.zeros(3)
    if na > 0 and la > 1:
        d += a / la * na
    if nb > 0 and lb > 1:
        e = b / lb
        d += np.array([n[1] * e[2] - n[2] * e[1], n[2] * e[0] - n[0] * e[2], n[0] * e[1] - n[1] * e[0]]) * nb
    l = math.sqrt(d @ d)
    if l < 1e-6:
        d = down - n * (down @ n)
        l = math.sqrt(d @ d)
    d = d / l
    return d, np.array([d[1] * n[2] - d[2] * n[1], d[2] * n[0] - d[0] * n[2], d[0] * n[1] - d[1] * n[0]])


@njit(cache=True)
def predict(index, pool, P, N, S, C, T, i, j, down, R, sig2, pred):
    """Position and normal of node (i, j) and the offsets of all its sheets, from the known neighbours. A plane is fitted to the offsets, with its slope damped."""
    H, Wd = S.shape
    q = np.zeros(3)
    n = np.zeros(3)
    sw = 0.0
    n4 = 0
    n8 = 0
    for a in range(max(i - 2, 0), min(i + 3, H)):
        for b in range(max(j - 2, 0), min(j + 3, Wd)):
            if S[a, b] != 1 or (a == i and b == j):
                continue
            n += C[a, b] * math.exp(-((a - i) ** 2 + (b - j) ** 2 - 1) / 2.0) * N[a, b]
            if abs(a - i) + abs(b - j) == 1:
                n4 += 1
            if max(abs(a - i), abs(b - j)) == 1:
                n8 += 1
    if n4 == 0 or n8 < 2:
        return 0, q, n, 0.0, 0.0
    n /= math.sqrt(n @ n) + 1e-12
    W = 2 * R + 1
    qs = np.empty((W * W, 3))
    ws = np.empty(W * W)
    ia = np.empty(W * W, np.int64)
    ib = np.empty(W * W, np.int64)
    m_ = 0
    for a in range(max(i - R, 0), min(i + R + 1, H)):
        for b in range(max(j - R, 0), min(j + R + 1, Wd)):
            if S[a, b] != 1 or (a == i and b == j):
                continue
            w = C[a, b] * math.exp(-((a - i) ** 2 + (b - j) ** 2 - 1) / sig2)
            if w < 1e-3:
                continue
            d, r = tangents(P, N, S, a, b, down)
            v = STEP * ((i - a) * d + (j - b) * r)
            l = math.sqrt(v @ v)
            m = n + N[a, b]
            m /= math.sqrt(m @ m)
            v = v - m * (v @ m)
            v *= l / (math.sqrt(v @ v) + 1e-9)  # chord of an arc
            qs[m_] = P[a, b] + v
            ws[m_] = w
            ia[m_] = a
            ib[m_] = b
            m_ += 1
            q += w * (P[a, b] + v)
            sw += w
    q /= sw
    t, coh = tensor_normal(index, pool, q, 11, 2)
    dn = t @ n
    if dn < 0:
        t = -t
        dn = -dn
    nn = n.copy()
    if dn > 0.8:
        nn = n * 0.25 + t * min(coh, 0.6)
        nn /= math.sqrt(nn @ nn)
    A = np.zeros((3, 3))
    y = np.zeros((3, L))
    for c in range(m_):
        g = np.array([1.0, float(ia[c] - i), float(ib[c] - j)])
        h = (qs[c] - q) @ nn
        for u in range(3):
            for v_ in range(3):
                A[u, v_] += ws[c] * g[u] * g[v_]
            for k in range(L):
                y[u, k] += ws[c] * g[u] * (h + T[ia[c], ib[c], k])
    A[1, 1] += 3.0 * sw
    A[2, 2] += 3.0 * sw
    sol = np.linalg.solve(A, y)
    for k in range(L):
        pred[k] = sol[0, k]
    return 1, q, nn, coh, dn


@njit(cache=True)
def follow(index, pool, pa, na, ta, pb, nb, pred, W, c0, c1, D):
    """Fewest off-sheet voxels on any path (slope up to 45 degrees) from each sheet at node a to every candidate place of the same sheet at node b."""
    e = pb - pa
    nt = min(max(int(math.sqrt(e @ e) + 0.5), 4), 63)
    inf = 1e6
    for t in range(1, nt + 1):
        f = t / nt
        n = na * (1 - f) + nb * f
        n /= math.sqrt(n @ n)
        z = pa[0] + f * e[0]
        y = pa[1] + f * e[1]
        x = pa[2] + f * e[2]
        for o in range(NP_):
            W[t, o] = 1.0 - (
                1 if vox(index, pool, z + (o - HP) * n[0], y + (o - HP) * n[1], x + (o - HP) * n[2]) == 1 else 0
            )
    for k in range(L):
        s0 = int(math.floor(HP + ta[k] + 0.5))
        g = int(math.floor(pred[k] + 0.5))
        if s0 < 2 or s0 > NP_ - 3 or HP + g < 2 or HP + g > NP_ - 3:
            for a in range(NU):
                D[k, a] = 4.0
            continue
        lo = s0
        hi = s0
        c0[:] = inf
        c0[s0] = 0.0
        for t in range(1, nt + 1):
            lo = max(lo - 1, 1)
            hi = min(hi + 1, NP_ - 2)
            for o in range(lo, hi + 1):
                v = c0[o]
                u = min(c0[o - 1], c0[o + 1]) + 0.1
                c1[o] = (u if u < v else v) + W[t, o]
            for o in range(lo, hi + 1):
                c0[o] = c1[o]
        for a in range(NU):
            o = HP + g + a - M
            D[k, a] = min(c0[o], 12.0) if 0 <= o < NP_ else 12.0


@njit(cache=True)
def support(index, pool, P, N, S, T, i, j, q, nn, pred, sup, W, c0, c1, D):
    """Mean over the known direct neighbours of the path cost to each candidate place of each sheet."""
    H, Wd = S.shape
    sup[:] = 0.0
    sw = 0.0
    pb = q.copy()
    for a in range(max(i - 1, 0), min(i + 2, H)):
        for b in range(max(j - 1, 0), min(j + 2, Wd)):
            if S[a, b] != 1 or (a == i and b == j):
                continue
            w = 1.0 if a == i or b == j else 0.5
            follow(index, pool, P[a, b], N[a, b], T[a, b], pb, nn, pred, W, c0, c1, D)
            sup += w * D
            sw += w
    sup /= max(sw, 1e-9)


@njit(cache=True)
def place(index, pool, P, N, S, C, T, disc, i, j, down, wt, w, p, nn, tt, f):
    """Best place for node (i, j). Returns (confidence, blocks missing)."""
    B, pred, sup, marg, pos, fw, bw, W, c0, c1, D = w
    ok, q, n0, coh, dn = predict(index, pool, P, N, S, C, T, i, j, down, PR, PS, pred)
    if not ok:
        return -1.0, 0
    d, r = frame(n0, down)
    miss = profile(index, pool, q, n0, d, r, disc, B)
    if miss > 0:
        return -2.0, miss
    support(index, pool, P, N, S, T, i, j, q, n0, pred, sup, W, c0, c1, D)
    conf = chain(B, pred, sup, wt, marg, pos, fw, bw)
    x = pos[K]
    # settle on the middle of the line, but only of the part that is nearer to us than to the next tracked sheet
    lo = max(-3.0, 0.5 * (pos[K - 1] - x))
    hi = min(3.0, 0.5 * (pos[K + 1] - x))
    m0 = 0.0
    m1 = 0.0
    for s in range(-3, 4):
        if s < lo or s > hi:
            continue
        c = HP + int(math.floor(x + 0.5)) + s
        if 0 <= c < NP_:
            m0 += B[c]
            m1 += B[c] * s
    if m0 > 0.5:
        x = x + 0.5 * m1 / m0
    c = HP + int(math.floor(x + 0.5))
    f[1] = max(B[c], max(B[c - 1], B[c + 1])) if 1 <= c < NP_ - 1 else 0.0
    u = int(math.floor(x + 0.5)) - int(math.floor(pred[K] + 0.5)) + M
    f[2] = math.exp(-sup[K, min(max(u, 0), NU - 1)] / 4)
    p[:] = q + x * n0
    nn[:] = n0
    worst = 0.0
    H, Wd = S.shape
    n8 = 0
    for k in range(L):
        tt[k] = pos[k] - x
    tt[K] = 0.0
    for a in range(max(i - 1, 0), min(i + 2, H)):
        for c in range(max(j - 1, 0), min(j + 2, Wd)):
            if S[a, c] != 1 or (a == i and c == j):
                continue
            m = n0 + N[a, c]
            m /= math.sqrt(m @ m)
            worst = max(worst, abs((p - P[a, c]) @ m))
            n8 += 1
    f[0] = conf
    f[3] = min(pos[K] - pos[K - 1], pos[K + 1] - pos[K])
    f[4] = worst
    f[5] = coh
    f[6] = dn
    f[7] = x
    if dn < 0.8:
        conf *= 0.7
    conf -= wt[9] * max(0, 4 - n8)
    if f[1] < 0.3:
        conf *= 0.8
    return conf, 0


@njit(cache=True)
def work():
    return (
        np.empty(NP_),
        np.empty(L),
        np.empty((L, NU)),
        np.empty((L, NU)),
        np.empty(L),
        np.empty((L, NU)),
        np.empty((L, NU)),
        np.empty((64, NP_)),
        np.empty(NP_),
        np.empty(NP_),
        np.empty((L, NU)),
    )


@njit(cache=True)
def grow(index, pool, P, N, S, C, T, Q, disc, down, wt, hz, clash, heap_in, limit, ring):
    # Places outside the disc wait: their turn drops by mu per radius. wide > 1 stretches the disc sideways.
    ci, cj, R, mu, wide = ring
    ri, rj = R / math.sqrt(wide), R * math.sqrt(wide)
    heap = [(-1.0, 0, 0)]
    heap.pop()
    for k in range(len(heap_in)):
        heap.append((-heap_in[k, 0], int(heap_in[k, 1]), int(heap_in[k, 2])))
    heapq.heapify(heap)
    H, Wd = S.shape
    p = np.empty(3)
    nn = np.empty(3)
    tt = np.empty(L)
    f = np.zeros(9)
    w = work()
    waiting = [(0, 0)]
    waiting.pop()
    acc = 0
    while (
        heap and acc < limit and not waiting
    ):  # stop at once when map blocks are missing: carrying on would break the best-first order
        c, i, j = heapq.heappop(heap)
        if S[i, j] == 1:
            continue
        conf, miss = place(index, pool, P, N, S, C, T, disc, i, j, down, wt, w, p, nn, tt, f)
        if conf == -2.0:
            waiting.append((i, j))
            continue
        if conf < hz:
            continue
        key = conf - mu * max(0.0, math.sqrt(((i - ci) / ri) ** 2 + ((j - cj) / rj) ** 2) - 1)
        if key < -c - 0.01 and heap and -heap[0][0] > key:
            heapq.heappush(heap, (-key, i, j))
            continue
        if f[4] > clash:
            S[i, j] = 2
            Q[i, j] = f
            continue
        S[i, j] = 1
        P[i, j] = p
        N[i, j] = nn
        C[i, j] = conf
        T[i, j] = tt
        Q[i, j] = f
        acc += 1
        for a in range(max(i - 1, 2), min(i + 2, H - 2)):
            for b in range(max(j - 1, 2), min(j + 2, Wd - 2)):
                if S[a, b] != 0:
                    continue
                n8 = 0
                for u in range(a - 1, a + 2):
                    for v in range(b - 1, b + 2):
                        if S[u, v] == 1:
                            n8 += 1
                cc, miss = place(index, pool, P, N, S, C, T, disc, a, b, down, wt, w, p, nn, tt, f)
                if cc == -2.0:
                    waiting.append((a, b))
                elif cc >= hz:
                    heapq.heappush(
                        heap, (mu * max(0.0, math.sqrt(((a - ci) / ri) ** 2 + ((b - cj) / rj) ** 2) - 1) - cc, a, b)
                    )
    h = np.empty((len(heap), 3))
    wa = np.empty((len(waiting), 2), np.int64)
    for k in range(len(heap)):
        h[k, 0] = -heap[k][0]
        h[k, 1] = heap[k][1]
        h[k, 2] = heap[k][2]
    for k in range(len(waiting)):
        wa[k, 0] = waiting[k][0]
        wa[k, 1] = waiting[k][1]
    return acc, h, wa


@njit(cache=True)
def relax(P, N, S, it, act):
    """Even out the grid spacing by sliding nodes inside the sheet's tangent plane."""
    H, Wd = S.shape
    for _ in range(it):
        for i in range(H):
            for j in range(Wd):
                if not act[i, j]:
                    continue
                f = np.zeros(3)
                w = 0.0
                for a in range(max(i - 2, 0), min(i + 3, H)):
                    for b in range(max(j - 2, 0), min(j + 3, Wd)):
                        if S[a, b] != 1 or (a == i and b == j):
                            continue
                        l0 = STEP * math.sqrt((a - i) ** 2 + (b - j) ** 2)
                        e = P[a, b] - P[i, j]
                        l = math.sqrt(e @ e) + 1e-9
                        g = 1.0 / ((a - i) ** 2 + (b - j) ** 2)
                        f += g * (l - l0) / l * e
                        w += g
                if w > 0:
                    f *= 0.6 / w
                    f -= N[i, j] * (f @ N[i, j])
                    P[i, j] += f


@njit(cache=True, parallel=True)
def settle(index, pool, P, N, S, C, T, disc, down, wt, act):
    """Place every known node again from all its neighbours, and move it there if it stays on the same line."""
    H, Wd = S.shape
    P2 = P.copy()
    N2 = N.copy()
    T2 = T.copy()
    C2 = C.copy()
    for i in prange(H):
        w = work()
        p = np.empty(3)
        nn = np.empty(3)
        tt = np.empty(L)
        f = np.zeros(9)
        for j in range(Wd):
            if not act[i, j]:
                continue
            conf, miss = place(index, pool, P, N, S, C, T, disc, i, j, down, wt, w, p, nn, tt, f)
            if conf < 0:
                continue
            h = (p - P[i, j]) @ nn
            if abs(h) < 3.5:
                P2[i, j] = P[i, j] + 0.5 * h * nn
                N2[i, j] = nn
                T2[i, j] = 0.5 * (T[i, j] + tt)
                C2[i, j] = 0.5 * (C[i, j] + conf)
            else:
                C2[i, j] = 0.5 * C[i, j]
    P[:] = P2
    N[:] = N2
    T[:] = T2
    C[:] = C2


def stack_at(vol, sp, n, down):
    """Offsets of the sheets above and below a flat seed patch, from the peaks of its mean profile."""
    s = np.zeros(NP_)
    B = np.empty(NP_)
    for p, m in zip(sp.reshape(-1, 3), n.reshape(-1, 3)):
        d, r = frame(m, down)
        profile(vol.index, vol.pool, p, m, d, r, DISC, B)
        s += B
    s /= sp.shape[0] * sp.shape[1]
    lab, m = ndimage.label(s > 0.35)
    c = []
    for k in range(1, m + 1):
        x = np.where(lab == k)[0] - HP
        w = len(x)
        if w > 11:
            c += [x[0] + w * 0.25, x[0] + w * 0.75]
        elif w >= 2:
            c.append(float((x * s[x + HP]).sum() / s[x + HP].sum()))
    c = np.array(sorted(c))
    o = int(np.abs(c).argmin())
    c -= c[o]
    gap = float(np.median(np.diff(c))) if len(c) > 2 else 16.0
    t = np.zeros(L)
    for k in range(1, K + 1):
        t[K + k] = c[o + k] if o + k < len(c) else t[K + k - 1] + gap
        t[K - k] = c[o - k] if o - k >= 0 else t[K - k + 1] - gap
    return t


def new_state(size):
    return dict(
        P=np.zeros((size, size, 3)),
        N=np.zeros((size, size, 3)),
        S=np.zeros((size, size), np.int8),
        C=np.zeros((size, size)),
        T=np.zeros((size, size, L)),
        Q=np.zeros((size, size, 9)),
    )


def start(vol, seed_xyz, size):
    f = int(round(MESH_STEP / STEP))
    if f > 1:  # seed patches come at 20-voxel spacing
        n = (seed_xyz.shape[0] - 1) * f + 1
        seed_xyz = np.stack(
            [
                ndimage.zoom(seed_xyz[..., k].astype(float), n / seed_xyz.shape[0], order=1, grid_mode=False)
                for k in range(3)
            ],
            -1,
        )
    n0 = seed_xyz.shape[0]
    o = size // 2 - n0 // 2
    g = new_state(size)
    sp = seed_xyz[..., ::-1].astype(np.float64)
    sl = (slice(o, o + n0),) * 2
    d0 = np.gradient(sp, axis=0)
    r0 = np.gradient(sp, axis=1)
    n = np.cross(d0, r0)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    if (np.cross(d0, n) * r0).sum() < 0:
        n = -n
    g["P"][sl] = sp
    g["N"][sl] = n
    g["S"][sl] = 1
    g["C"][sl] = 1.0
    g["down"] = d0[n0 // 2, n0 // 2] / np.linalg.norm(d0[n0 // 2, n0 // 2])
    vol.load_around(sp.reshape(-1, 3), 130)
    g["T"][sl] = stack_at(vol, sp, n, g["down"])
    g["Q"][sl] = 1.0
    return g


def tidy(vol, g, wt=WT, it=12, near=None, reach=5):
    """Even out and re-place the nodes within `reach` of the mask `near` (all nodes without a mask)."""
    act = g["S"] == 1
    if near is not None:
        act &= ndimage.distance_transform_cdt(~near) <= reach
    box = ndimage.find_objects(act.astype(np.int8))
    if not box:
        return
    sl = tuple(slice(max(b.start - 8, 0), b.stop + 8) for b in box[0])
    v = [g[k][sl] for k in "PNSCT"]
    act = act[sl].copy()
    v = [np.ascontiguousarray(x) for x in v]
    relax(v[0], v[1], v[2], it, act)
    settle(vol.index, vol.pool, *v, DISC, g["down"], wt, act)
    for k, x in zip("PNSCT", v):
        g[k][sl] = x


def rim_of(S):
    r = np.argwhere(ndimage.binary_dilation(S == 1, np.ones((3, 3))) & (S == 0))
    return np.column_stack([np.ones(len(r)), r]).astype(float)


def expand(vol, g, thr, max_nodes, clash=4.5, every=1500, wt=WT, ring=(0.0, 0.0, 1e9, 0.0, 1.0)):
    S = g["S"]
    heap = rim_of(S)
    since = 0
    old = S == 1
    vol.load_around(g["P"][old & ndimage.binary_dilation(S == 0, np.ones((3, 3)))], 260)
    while True:
        acc, heap, wait = grow(
            vol.index,
            vol.pool,
            g["P"],
            g["N"],
            S,
            g["C"],
            g["T"],
            g["Q"],
            DISC,
            g["down"],
            wt,
            thr,
            clash,
            heap,
            every - since,
            ring,
        )
        since += acc
        if len(wait):
            w = np.unique(wait, axis=0)
            m = np.zeros(S.shape, bool)
            m[tuple(w.T)] = True
            vol.load_around(g["P"][ndimage.binary_dilation(m, np.ones((3, 3)), 2) & (S == 1)], 260)
            heap = np.concatenate([heap.reshape(-1, 3), np.column_stack([np.ones(len(w)), w])])
        if since >= every or not len(heap):
            tidy(vol, g, wt, near=(S == 1) & ~old)
            old = S == 1
            done = since == 0 and not len(wait)
            since = 0
            heap = rim_of(S)
            n = int((S == 1).sum())
            if done or n >= max_nodes:
                return g


def to_xyz(g, keep=None):
    k = g["S"] == 1 if keep is None else keep
    f = int(round(MESH_STEP / STEP))
    if f > 1:  # write at 20-voxel spacing, keeping nodes that exist
        c = k.shape[0] // 2 % f
        h = dict(P=g["P"][c::f, c::f], S=np.where(k, 1, 0)[c::f, c::f])
        k = h["S"] == 1
        g = h
    P = np.where(k[..., None], g["P"], -1)[..., ::-1]
    ok = np.argwhere(k)
    a = np.maximum(ok.min(0) - 2, 0)
    b = ok.max(0) + 3
    sl = (slice(a[0], b[0]), slice(a[1], b[1]))
    return P[sl].copy(), sl
