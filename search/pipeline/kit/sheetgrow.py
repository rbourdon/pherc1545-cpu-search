"""Grow meshes that stay on one papyrus sheet. Used by sweep.py.

The plain grower fails on most of these scrolls for two reasons: random seeds often sit where the surface map
cannot separate the wraps, and vc_grow_seg_from_seed starts from a quad lying in the XY plane, at right angles to
the sheet. The mesh then cuts across wraps (ct_mid.jpg shows streaks fanning out instead of a woven grid).

1. block_map + select_seeds: score the published surface map block by block for how sheet-like it is, then take
   seeds from the middle of the widest clean areas. About 3 minutes per scroll, 3 threads.
2. seed_patch: build a 9 x 9 point patch lying on the sheet at the seed, columns running down the scroll. The
   grower starts from it through its --resume option, so rendered maps also come out nearly upright.
3. sheet_mask: check every mesh point against the surface map (on a sheet voxel, and parallel to the local sheet).
   apply_mask sets the bad parts to -1, so rendering, ink maps and rhythm skip them.
"""
import concurrent.futures as cf, json, os
import numpy as np
from scipy import ndimage

B = 16           # block side in level-2 voxels, 64 at level 0
S = B * 4
STEP = 20        # mesh spacing in level-0 voxels; must match the normal grids' spiral-step


def zarr_arr(url, level):
    import zarr
    return zarr.open_array(store=zarr.storage.FsspecStore.from_url(f"{url.rstrip('/')}/{level}", read_only=True), mode="r")


def _coherence(T):
    """(largest - middle eigenvalue) / sum: 1 for clean parallel sheets, 0 for no preferred direction. And the normal."""
    w, v = np.linalg.eigh(T)
    return (w[..., 2] - w[..., 1]) / (w.sum(-1) + 1e-9), v[..., 2]


def _block_tensor(b):
    """Structure tensor per B^3 block of a float array that has one voxel of margin on every side."""
    g = [0.5 * (b[2:, 1:-1, 1:-1] - b[:-2, 1:-1, 1:-1]), 0.5 * (b[1:-1, 2:, 1:-1] - b[1:-1, :-2, 1:-1]),
         0.5 * (b[1:-1, 1:-1, 2:] - b[1:-1, 1:-1, :-2])]
    n = [x // B for x in g[0].shape]
    T = np.empty(n + [3, 3], np.float32)
    for i in range(3):
        for j in range(i, 3):
            T[..., i, j] = T[..., j, i] = (g[i] * g[j]).reshape(n[0], B, n[1], B, n[2], B).mean((1, 3, 5))
    return T


def block_map(cfg, n_slabs=12, workers=3):
    """Structure tensors on n_slabs horizontal slabs, 4 blocks thick, spread over the scroll height."""
    s2 = zarr_arr(cfg["surface"], 2); Z, Y, X = s2.shape; thick = 4 * B
    z0s = np.linspace(0.06 * Z, 0.94 * Z - thick, n_slabs).astype(int)
    ny, nx = (Y - 2) // B, (X - 2) // B
    def tile(a):
        z, ty, tx = a
        b = np.asarray(s2[z - 1:z + thick + 1, ty * B:1 + min(ty + 32, ny) * B + 1, tx * B:1 + min(tx + 32, nx) * B + 1])
        return a, _block_tensor((b > 0).astype(np.float32)) if b.any() else None
    out = np.zeros((n_slabs, ny, nx, 3, 3), np.float32)
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, z in enumerate(z0s):
            for (_, ty, tx), T in ex.map(tile, [(z, ty, tx) for ty in range(0, ny, 32) for tx in range(0, nx, 32)]):
                if T is not None: out[i, ty:ty + T.shape[1], tx:tx + T.shape[2]] = T.mean(0)
    return z0s, out


def _line_scores(C, N, edge_ok):
    """Follow the sheet 10 blocks each way in the horizontal plane and add up how clean it is."""
    ny, nx = C.shape; yy, xx = np.mgrid[0:ny, 0:nx]; tot = np.zeros((ny, nx))
    for sgn in (1, -1):
        p = np.stack([yy, xx], -1).astype(float); t = np.stack([-N[..., 2], N[..., 1]], -1)
        t /= np.linalg.norm(t, axis=-1, keepdims=True) + 1e-9; t *= sgn; alive = np.ones((ny, nx))
        for _ in range(10):
            p = p + t; q = np.clip(np.round(p).astype(int), 0, [ny - 1, nx - 1]); c = C[q[..., 0], q[..., 1]]; n = N[q[..., 0], q[..., 1]]
            tn = np.stack([-n[..., 2], n[..., 1]], -1); tn /= np.linalg.norm(tn, axis=-1, keepdims=True) + 1e-9
            dot = (tn * t).sum(-1); tn *= np.sign(dot)[..., None]
            alive *= np.where((np.abs(dot) > 0.85) & (c > 0.3), 1, 0.5); tot += alive * c; t = tn
    return np.where(edge_ok & (C > 0.35) & (np.abs(N[..., 0]) < 0.6), tot + C, 0)


def select_seeds(cfg, n=60, workers=3):
    z0s, T = block_map(cfg, workers=workers)
    has = T.trace(axis1=-2, axis2=-1) > 1e-3
    C, N = _coherence(np.stack([ndimage.uniform_filter(t, (3, 3, 1, 1)) for t in T])); C[~has] = 0
    # Stay at least 300 voxels from the edge of the masked scan: the surface map has false flat sheets there.
    lvl = 2 ** cfg.get("render_level", 0); f4 = 16 // lvl
    v4 = np.asarray(zarr_arr(cfg["volume"], 4)[::2, ::2, ::2]) > 0; f8 = 2 * f4
    E = ndimage.distance_transform_edt(v4) * f8
    ny, nx = C.shape[1:]; iy = np.minimum((np.arange(ny) * S + S // 2) // f8, E.shape[1] - 1); ix = np.minimum((np.arange(nx) * S + S // 2) // f8, E.shape[2] - 1)
    sc = np.stack([_line_scores(C[i], N[i], E[min((z0s[i] * 4 + 2 * S) // f8, E.shape[0] - 1)][np.ix_(iy, ix)] > 300) for i in range(len(C))])
    cand = []
    while len(cand) < 72 and sc.max() > 0:
        i, y, x = np.unravel_index(sc.argmax(), sc.shape); cand.append((i, y, x))
        sc[i, max(y - 5, 0):y + 6, max(x - 5, 0):x + 6] = 0
        if sum(c[0] == i for c in cand) >= 6: sc[i] = 0
    s2, s0 = zarr_arr(cfg["surface"], 2), zarr_arr(cfg["surface"], 0)
    with cf.ThreadPoolExecutor(workers) as ex:
        r = [s for s in ex.map(lambda c: _local_seed(cfg, s2, s0, (int(z0s[c[0]] + 2 * B) // B, int(c[1]), int(c[2]))), cand) if s]
    r.sort(key=lambda s: -s["clean_area_cm2"] * s["block_coherence"])
    first, later = [], []          # overlapping neighbours go to the back of the list
    for s in r:
        p = np.array([s["x"], s["y"], s["z"]])
        (later if any(np.linalg.norm(p - [o["x"], o["y"], o["z"]]) < 900 for o in first) else first).append(s)
    return (first + later)[:n]


def _local_seed(cfg, s2, s0, c, H=12):
    """Walk outward over the sheet through a (2H+1)^3 block cube round c, count clean blocks, pick the best seed voxel."""
    lo = np.array(c) - H
    if (lo < 0).any(): return None
    a = lo * B; m = (2 * H + 1) * B + 2
    b = np.asarray(s2[a[0]:a[0] + m, a[1]:a[1] + m, a[2]:a[2] + m])
    if b.shape != (m,) * 3: return None
    C, N = _coherence(ndimage.uniform_filter(_block_tensor((b > 0).astype(np.float32)), (3, 3, 3, 1, 1)))
    n0 = N[H, H, H]; u = np.array([1., 0, 0]) - n0 * n0[0]; u /= np.linalg.norm(u) + 1e-9; r = np.cross(u, n0)
    grid = {(0, 0): np.full(3, float(H))}; queue = [(0, 0)]; qual = 0.0
    while queue:
        g = queue.pop(0); p = grid[g]; nn = N[tuple(np.round(p).astype(int))]
        uu = u - nn * (u @ nn); uu /= np.linalg.norm(uu) + 1e-9; rr = np.cross(uu, nn); rr *= np.sign(rr @ r) or 1
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            h = (g[0] + d[0], g[1] + d[1]); q = p + d[0] * uu + d[1] * rr; k = np.round(q).astype(int)
            if h in grid or max(map(abs, h)) > H or (k < 0).any() or (k > 2 * H).any(): continue
            if C[tuple(k)] < 0.45 or abs(N[tuple(k)] @ nn) < 0.9: continue
            grid[h] = q; queue.append(h); qual += C[tuple(k)]
    R = 48; o = np.array(c) * S + S // 2 + 4 - R
    bl = np.asarray(s0[o[0]:o[0] + 2 * R, o[1]:o[1] + 2 * R, o[2]:o[2] + 2 * R]) > 0
    pts = np.argwhere(bl[16:-16, 16:-16, 16:-16]) + 16
    if not len(pts): return None
    G = np.gradient(ndimage.gaussian_filter(bl.astype(np.float32), 2)); best = (-1, None)
    for q in pts[np.random.default_rng(0).choice(len(pts), min(60, len(pts)), replace=False)]:
        w = tuple(slice(i - 14, i + 15) for i in q); M = np.stack([x[w] for x in G]).reshape(3, -1); coh = float(_coherence(M @ M.T)[0])
        if coh > best[0]: best = (coh, q)
    z, y, x = (int(v) for v in best[1] + o)
    return {"x": x, "y": y, "z": z, "clean_area_cm2": round(len(grid) * (S * cfg["um_per_px"] * 1e-4) ** 2, 2),
            "block_coherence": round(float(qual / max(len(grid) - 1, 1)), 2), "seed_coherence": round(best[0], 2)}


def seed_patch(cfg, seed, out, half=4):
    """Write a (2 half + 1)^2 tifxyz patch that lies on the sheet at the seed, for vc_grow_seg_from_seed --resume."""
    import tifffile
    s0 = zarr_arr(cfg["surface"], 0); c = np.array([seed["z"], seed["y"], seed["x"]]); R = half * STEP + 40
    lo = np.maximum(c - R, 0); b = np.asarray(s0[lo[0]:c[0] + R, lo[1]:c[1] + R, lo[2]:c[2] + R]) > 0
    o = c - lo; g = ndimage.gaussian_filter(b.astype(np.float32), 2.0); G = np.gradient(g)
    def normal(p, r):
        w = tuple(slice(max(a - r, 0), a + r) for a in np.round(p).astype(int)); M = np.stack([x[w] for x in G]).reshape(3, -1)
        coh, n = _coherence(M @ M.T); return n, float(coh)
    n, coh = normal(o, 20)
    down = np.array([1., 0, 0]) - n * n[0]
    if np.linalg.norm(down) < 0.3: down = np.array([0, 1., 0]) - n * n[1]
    down /= np.linalg.norm(down); right = np.cross(down, n)
    K = 2 * half + 1; P = np.zeros((K, K, 3)); P[half, half] = o; Nn = {(half, half): n}; missed = 0
    order = sorted((abs(i - half) + abs(j - half), i, j) for i in range(K) for j in range(K))[1:]
    for _, i, j in order:
        pred, ns = [], []
        for di, dj in {(int(np.sign(half - i)), 0), (0, int(np.sign(half - j)))} - {(0, 0)}:   # neighbours nearer the seed
            a = (i + di, j + dj); m = Nn[a]; dd = down - m * (down @ m); dd /= np.linalg.norm(dd); rr = np.cross(dd, m)
            if rr @ right < 0: rr = -rr
            pred.append(P[a] - STEP * (di * dd + dj * rr)); ns.append(m)
        p = np.mean(pred, 0); m = np.mean(ns, 0); m /= np.linalg.norm(m)
        t = np.arange(-6, 6.01, 0.5); v = ndimage.map_coordinates(g, p[:, None] + m[:, None] * t, order=1)
        if v.max() > 0.15: p = p + m * t[(v * np.exp(-(t / 4) ** 2)).argmax()]
        else: missed += 1
        P[i, j] = p; m2, c2 = normal(p, 12); m2 = m2 if m2 @ n > 0 else -m2
        Nn[(i, j)] = m2 if c2 > 0.3 and m2 @ m > 0.85 else m
    xyz = (P + lo)[..., ::-1].astype(np.float32); os.makedirs(out, exist_ok=True)
    for k, a in enumerate("xyz"): tifffile.imwrite(f"{out}/{a}.tif", xyz[..., k])
    r = np.abs(np.arange(K) - half); tifffile.imwrite(f"{out}/generations.tif", (np.maximum(r[:, None], r[None]) + 1).astype(np.uint16))
    json.dump({"format": "tifxyz", "type": "seg", "uuid": os.path.basename(out), "scale": [1 / STEP, 1 / STEP],
               "bbox": [xyz.reshape(-1, 3).min(0).tolist(), xyz.reshape(-1, 3).max(0).tolist()]}, open(f"{out}/meta.json", "w"))
    return {"coherence": round(coh, 3), "missed": missed}


def sheet_mask(cfg, mesh_dir, max_angle=25, workers=4, tile=10):
    """Per mesh point: is a sheet voxel within ~3 voxels, and the mesh within max_angle of the local sheet?
    Works on level 1 of the surface map. Returns (on_sheet, angle_deg, valid) at grid resolution."""
    import tifffile
    P = np.stack([tifffile.imread(f"{mesh_dir}/{c}.tif") for c in "xyz"], -1).astype(np.float64); valid = (P > 0).all(-1)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
    s1 = zarr_arr(cfg["surface"], 1); H = 10; on = np.zeros(valid.shape, bool); ang = np.full(valid.shape, 90.0)
    core = ndimage.binary_erosion(valid)                      # edge points have no reliable mesh normal
    def one(rc):
        sl = (slice(rc[0], rc[0] + tile), slice(rc[1], rc[1] + tile)); m = core[sl]
        if not m.any(): return
        q = P[sl][m][:, ::-1] / 2; nn = N[sl][m][:, ::-1]; lo = np.maximum(np.floor(q.min(0)).astype(int) - H, 0); hi = np.ceil(q.max(0)).astype(int) + H + 1
        b = np.asarray(s1[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) > 0
        k = np.round(q - lo).astype(int); k = np.minimum(k, np.array(b.shape) - 1)
        near = ndimage.maximum_filter(b, 3)[tuple(k.T)]
        G = np.gradient(ndimage.gaussian_filter(b.astype(np.float32), 1)); T = np.empty((len(k), 3, 3))
        for i in range(3):
            for j in range(i, 3): T[:, i, j] = T[:, j, i] = ndimage.uniform_filter(G[i] * G[j], 13)[tuple(k.T)]
        _, sn = _coherence(T); a = np.full(m.shape, 90.0); o = np.zeros(m.shape, bool)
        a[m] = np.degrees(np.arccos(np.clip(np.abs((sn * nn).sum(-1)), 0, 1))); o[m] = near; ang[sl] = a; on[sl] = o
    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [(r, c) for r in range(0, valid.shape[0], tile) for c in range(0, valid.shape[1], tile)]))
    return on, ang, valid


def apply_mask(cfg, mesh_dir, max_angle=25, workers=4):
    """Blank the parts of a mesh that leave the sheet (the untouched mesh is kept in <mesh>_full). Returns a summary."""
    import shutil, tifffile
    from PIL import Image
    on, ang, valid = sheet_mask(cfg, mesh_dir, max_angle, workers); core = ndimage.binary_erosion(valid); ok = on & (ang < max_angle)
    # Judge a point by its 5 x 5 neighbourhood, so one noisy point does not punch a hole. Then drop islands under 0.1 cm2.
    w = ndimage.uniform_filter(core.astype(np.float32), 5) + 1e-6
    keep = valid & (ndimage.uniform_filter((core & (ang < max_angle)).astype(np.float32), 5) / w > 0.6) & (ndimage.uniform_filter((core & on).astype(np.float32), 5) / w > 0.5)
    cell = (STEP * cfg["um_per_px"] * 1e-4) ** 2
    lab, n = ndimage.label(~keep & valid); sz = ndimage.sum_labels(np.ones_like(lab), lab, range(1, n + 1)) if n else []
    for i, s in enumerate(sz):
        if s <= 40: keep[lab == i + 1] = True      # small gaps (under about 1.2 x 1.2 mm) read better filled than cut out
    lab, n = ndimage.label(keep); sz = ndimage.sum_labels(np.ones_like(lab), lab, range(1, n + 1)) if n else []
    for i, s in enumerate(sz):
        if s * cell < 0.1: keep[lab == i + 1] = False
    full = mesh_dir.rstrip("/") + "_full"
    if not os.path.exists(full): shutil.copytree(mesh_dir, full)
    for c in "xyz":
        a = tifffile.imread(f"{full}/{c}.tif"); a[~keep] = -1; tifffile.imwrite(f"{mesh_dir}/{c}.tif", a)
    Image.fromarray((keep * 255).astype(np.uint8)).save(os.path.join(os.path.dirname(mesh_dir.rstrip("/")), "onsheet.png"))
    return {"onsheet_points": round(float(ok[core].mean()), 3), "angle_ok_points": round(float((ang < max_angle)[core].mean()), 3),
            "kept_fraction": round(float(keep.sum() / max(valid.sum(), 1)), 3), "kept_cm2": round(float(keep.sum() * cell), 2)}
