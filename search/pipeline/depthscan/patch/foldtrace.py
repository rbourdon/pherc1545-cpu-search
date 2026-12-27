# Copy of tracer/sheettrace.py with two env settings by the 175 thread (24 Dec 2026): BELOW=n or ABOVE=n closes the map n nodes under / over the start patch, so a trace
# must go round a sharp fold instead of spending its nodes on the flat side. Start patch: 5 x 5 nodes cut from the top (or bottom) edge of a good trace. Then step on from the new edge.
# Example: ABOVE/BELOW=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/vc/env314/bin/python -I foldtrace.py PHerc1545 --start START_DIR --name NAME --out OUT --nodes 500 --wide 0.5 --seconds 200 --checks 0
"""Trace papyrus sheets through a surface map without hopping to a neighbouring wrap.

  python -I sheettrace.py SCROLL_KEY --seeds 3,4,5 --out MESH_ROOT     seeds from sweeps/SCROLL_KEY/seeds_sheet.json
  python -I sheettrace.py SCROLL_KEY --start DIR --name s003 --out MESH_ROOT   start from a small patch (tifxyz folder)

For every seed this writes MESH_ROOT/<name>/mesh (the largest piece that holds together on one wrap, without the parts that
a second trace disputes), the next pieces as <name>b, <name>c, and sheet.json with the numbers. checked.png shows what the
second traces confirmed (white), did not reach (grey) and disputed (dark). Feed MESH_ROOT to kit/sweep_meshes.py --root to render and ink-read.
See README.md for how it works and how it was tested.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = "/tmp/vc/repo/tracer"
sys.path.insert(0, HERE)
import confirm
import kernels as T
import split
import unwrap
from mapblocks import BlockVol

K3 = np.ones((3, 3))
FILL = 0.6  # share of the disc that is filled before it widens
SOFT = 0.1  # how strongly places outside the disc wait (confidence per disc radius)
APART = 160  # voxels along the sheet: nodes further apart than this on the map can't be at the same place in the scan


def reseat(g, L):
    """Move parts that sit L wraps off onto our wrap, using the neighbouring sheets that every node keeps track of."""
    P, N, Ts = g["P"], g["N"], g["T"]
    for l in np.unique(L[(L != 0) & (L != 99)]).astype(int):
        m = L == l
        if abs(l) > T.K - 1:
            g["S"][m] = 0
            continue
        old = Ts[m]
        shift = old[:, T.K - l]
        gap = np.abs(np.diff(old, axis=1)).mean(1)
        new = np.empty_like(old)
        for k in range(T.L):
            j = k - l
            over = 0 if 0 <= j < T.L else (j - T.L + 1 if j >= T.L else j)
            new[:, k] = old[:, min(max(j, 0), T.L - 1)] - shift + over * gap
        P[m] += shift[:, None] * N[m]
        Ts[m] = new
        g["C"][m] *= 0.8


def heal(vol, g, rounds=3):
    """Find the parts that slipped to another wrap and move them back, a few times; then drop what still disagrees.
    Returns the number of nodes moved, the number dropped, and the clashes left."""
    S = g["S"]
    S[S == 2] = 0
    moved = 0
    for r in range(rounds + 1):
        d = ndimage.distance_transform_cdt(S == 1)
        L, clashes, _ = unwrap.split(g, d == d.max())
        best = (0, 0)
        for l in np.unique(L[L != 99]):  # our wrap is the one with the largest connected part
            n = np.bincount(ndimage.label(L == l, K3)[0].ravel())[1:].max()
            if n > best[0]:
                best = (int(n), l)
        L = np.where(L == 99, 99, L - best[1])
        bad = (L != 0) & (L != 99)
        if not bad.any() or r == rounds:
            break
        reseat(g, L)
        moved += int(bad.sum())
        T.tidy(vol, g, near=bad)
        S[(S == 1) & (g["C"] < 0.4)] = 0
    keep = (L == 0) & (S == 1)
    lab = ndimage.label(keep, K3)[0]
    keep &= lab == np.bincount(lab[lab > 0]).argmax()
    drop = (S == 1) & ~keep
    S[drop] = 0
    return moved, int(drop.sum()), clashes


def drop_doubles(g):
    """A trace can turn round, at a hole or a crumpled strip, and cover the same papyrus a second time. Find nodes that lie at
    the same place in the scan but far apart on the map, and drop the copy further from the start patch, with all that hangs
    on it alone. Returns the mask of the dropped doubles."""
    S = g["S"]
    drop = np.zeros(S.shape, bool)
    at = np.argwhere(S == 1)
    P, N = g["P"][S == 1], g["N"][S == 1]
    pairs = cKDTree(P).query_pairs(0.9 * T.STEP, output_type="ndarray")
    pairs = pairs[np.abs(at[pairs[:, 0]] - at[pairs[:, 1]]).max(1) > APART / T.STEP]
    a, b = pairs.T
    pairs = pairs[np.abs(((P[a] - P[b]) * N[a]).sum(1)) < 4.5]  # further than that is the next wrap
    if not len(pairs):
        return drop
    middle = at[np.linalg.norm(at - np.array(S.shape) // 2, axis=1).argmin()]
    steps = np.full(S.shape, -1)  # distance from the start patch, walking over the trace
    front = np.zeros(S.shape, bool)
    front[tuple(middle)] = True
    k = 0
    while front.any():
        steps[front] = k
        front = ndimage.binary_dilation(front, K3) & (S == 1) & (steps < 0)
        k += 1
    far = steps[tuple(at.T)]
    far[far < 0] = k
    a, b = pairs.T
    drop[tuple(at[np.where(far[a] > far[b], a, b)].T)] = True
    lab = ndimage.label((S == 1) & ~drop, K3)[0]
    S[(S == 1) & (lab != lab[tuple(middle)])] = 0
    return drop


def start_problem(X):
    """What is wrong with a start patch, or None."""
    if X.ndim != 3 or X.shape[0] != X.shape[1] or X.shape[0] < 3:
        return f"it must be square, 9 x 9 nodes is usual, and this one is {' x '.join(map(str, X.shape[:2]))}"
    missing = int((~(np.isfinite(X) & (X > 0)).all(-1)).sum())
    if missing:
        return f"{missing} of its {X.shape[0] * X.shape[1]} nodes are missing (-1 or nan). Move the window or fill the gaps"
    return None


def trace(
    vol,
    start_xyz,
    nodes=13200,
    stage=500,
    thr=0.8,
    size=401,
    seconds=420,
    max_rounds=200,
    wide=1.0,
    log=None,
    keep=None,
):
    """Grow from a small start patch, clearest places first, inside a disc that widens only as it fills up, so that loops
    close early and slips show. After every stage the slipped parts are found and moved back. nodes, stage and size
    count 20-voxel nodes (13,200 nodes is 4.6 cm2 at 9.36 um). wide > 1 stretches the disc along the rows of the start patch.
    """
    problem = start_problem(start_xyz)
    if problem:
        raise ValueError(f"bad start patch: {problem}")
    f = round(T.MESH_STEP / T.STEP)
    nodes *= f * f
    stage *= f * f
    g = T.start(vol, start_xyz, (size - 1) * f + 1)
    if keep and os.path.exists(keep):
        with np.load(keep) as old:
            g.update({k: old[k] for k in old.files})
    S = g["S"]
    yy, xx = np.indices(S.shape)
    saved = time.time()
    t = time.time()
    n = int((S == 1).sum())
    best, top, stuck, R, last = 0, None, 0, 0.0, stage
    closed = np.zeros(S.shape, bool)  # map places that would cover papyrus a second time
    _mid = np.array(S.shape) // 2; _h = int(float(os.environ.get('BELOW', '99')) * f)
    if _h < 99 * f: closed |= yy > _mid[0] + _h
    _a = float(os.environ.get('ABOVE', '99'))
    if _a < 99: closed |= yy < _mid[0] - int(_a * f)
    for r in range(max_rounds):
        m = S == 1
        R = max(R * (1.0 if last > 0.4 * stage else 1.1), math.sqrt((n + stage) / (FILL * math.pi)))
        S[closed & (S == 0)] = 2
        ring = (float(yy[m].mean()), float(xx[m].mean()), float(R), SOFT, float(wide))
        T.expand(vol, g, thr, min(n + stage, nodes + stage // 2), every=stage, ring=ring)
        moved, dropped, clashes = heal(vol, g)
        doubles = drop_doubles(g)
        closed |= doubles
        last = int((S == 1).sum()) - n
        n += last
        if log:
            twice = f", {doubles.sum()} doubled" if doubles.any() else ""
            log(
                f"  round {r}: {n} nodes, {moved} moved, {dropped} dropped, {clashes} clashes{twice}, {time.time() - t:.0f} s"
            )
        stuck = 0 if n > best * 1.01 else stuck + 1
        if n > best:
            best = n
            top = {k: g[k].copy() for k in "PNSCQT"}
        if keep and time.time() - saved > 180:
            np.savez(keep + ".part.npz", **{k: g[k] for k in "PNSCQT"})
            os.replace(keep + ".part.npz", keep)
            saved = time.time()
        if r == 0:
            t = time.time()  # the first round also compiles the kernels: don't count it
        if n >= nodes or stuck > 6 or time.time() - t > seconds:
            break
    if n < best:
        g.update(top)
    return g


def load_mesh(d):
    return np.stack([tifffile.imread(f"{d}/{c}.tif") for c in "xyz"], -1).astype(np.float64)


def save_mesh(d, X):
    """Write a tifxyz mesh (x/y/z.tif, -1 where there is no node, and meta.json)."""
    os.makedirs(d, exist_ok=True)
    for j, c in enumerate("xyz"):
        tifffile.imwrite(f"{d}/{c}.tif", X[..., j].astype(np.float32))
    p = X[(X > 0).all(-1)]
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": os.path.basename(os.path.dirname(os.path.abspath(d))),
        "scale": [1 / T.MESH_STEP] * 2,
        "bbox": [p.min(0).tolist(), p.max(0).tolist()],
    }
    json.dump(meta, open(f"{d}/meta.json", "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key")
    ap.add_argument("--seeds", default="", help="indices in the scroll's seed list, e.g. 3,4,5")
    ap.add_argument("--start", help="folder with a small tifxyz start patch, instead of --seeds")
    ap.add_argument("--name", default="t000", help="name of the result when --start is used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kit", default=os.path.join(HERE, "..", "kit"))
    ap.add_argument("--sweeps", default=os.path.join(HERE, "..", "sweeps"))
    ap.add_argument("--cache", default="/tmp/vc/surface_cache", help="local copy of the map chunks that were used")
    ap.add_argument("--seconds", type=float, default=420, help="time limit per patch")
    ap.add_argument("--nodes", type=int, default=13200, help="stop at this many 20-voxel nodes (13200 = 4.6 cm2)")
    ap.add_argument("--wide", type=float, default=1.0, help="2 = twice as wide as high, along the start patch's rows")
    ap.add_argument(
        "--checks", type=int, default=2, help="second traces per piece, from corners far apart. 0 skips the check"
    )
    ap.add_argument("--check-seconds", type=float, default=90, help="time limit per second trace")
    ap.add_argument("--min-cm2", type=float, default=0.5, help="smallest extra piece to keep")
    a = ap.parse_args()
    if a.start:
        problem = start_problem(load_mesh(a.start))
        if problem:
            ap.error(f"start patch {a.start}: {problem}")
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.kit}/scrolls.json"))[a.key]
    cell = (T.STEP * cfg["um_per_px"] * 1e-4) ** 2
    vol = BlockVol(cfg["surface"], cache=f"{a.cache}/{a.key}")
    jobs = [(a.name, a.start, None)] if a.start else []
    if a.seeds:
        sys.path.insert(0, a.kit)
        import sheetgrow

        seeds = json.load(open(f"{a.sweeps}/{a.key}/seeds_sheet.json"))
        for i in map(int, a.seeds.split(",")):
            d = f"{a.out}/starts/s{i:03d}"
            sheetgrow.seed_patch(cfg, seeds[i], d)
            jobs.append((f"s{i:03d}", d, seeds[i]))
    for name, start, seed in jobs:
        problem = start_problem(load_mesh(start))
        if problem:
            print(f"{name} skipped, bad start patch: {problem}", flush=True)
            continue
        t = time.time()
        g = trace(
            vol,
            load_mesh(start),
            nodes=a.nodes,
            seconds=a.seconds,
            wide=a.wide,
            log=lambda s: print(s, flush=True),
            keep=f"{a.out}/{name}_unfinished.npz",
        )
        ps = split.pieces(vol, g)
        areas = [round(float(p.sum() * cell), 2) for p in ps]
        print(name, "pieces", areas, f"{time.time() - t:.0f} s", flush=True)
        for k, p in enumerate(ps):
            if k and areas[k] < a.min_cm2:
                continue
            d = f"{a.out}/{name}{'' if not k else chr(97 + k)}"
            X, _ = T.to_xyz(dict(g, S=np.where(p, 1, 0)), p)
            ok = (X > 0).all(-1)
            unit = (T.MESH_STEP * cfg["um_per_px"] * 1e-4) ** 2
            others = []
            for start2 in confirm.corners(X, a.checks):
                h = trace(vol, start2, nodes=int(ok.sum() / max(a.checks, 1) * 1.3), seconds=a.check_seconds)
                q = split.pieces(vol, h)
                if q:
                    others.append(T.to_xyz(dict(h, S=np.where(q[0], 1, 0)), q[0])[0])
            yes, no = confirm.verdict(X, others)
            kept = np.where((ok & ~no)[..., None], X, -1)
            save_mesh(f"{d}/mesh", kept)
            save_mesh(f"{d}/mesh_full", X)
            Image.fromarray(((ok & ~no) * 255).astype(np.uint8)).save(f"{d}/onsheet.png")
            Image.fromarray(np.where(yes, 255, np.where(no, 60, ok * 150)).astype(np.uint8)).save(f"{d}/checked.png")
            info = {
                "kept_cm2": round(float((ok & ~no).sum() * unit), 2),
                "confirmed_cm2": round(float(yes.sum() * unit), 2),
                "disputed_cm2": round(float(no.sum() * unit), 2),
                "piece": k,
                "pieces_cm2": areas,
                "seed": seed,
                "tracer": "sheettrace 1",
                "confidence": round(float(g["C"][p].mean()), 3),
                "seconds": round(time.time() - t),
            }
            print(f"  {os.path.basename(d)}:", {c: info[c] for c in list(info)[:3]}, flush=True)
            json.dump(info, open(f"{d}/sheet.json", "w"))
        if os.path.exists(f"{a.out}/{name}_unfinished.npz"):
            os.remove(f"{a.out}/{name}_unfinished.npz")


if __name__ == "__main__":
    main()
