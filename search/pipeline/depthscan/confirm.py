"""Second look at one shape found by depthscan.py: all readers, both faces, and the raw scan layer by layer.

confirm.py SCAN_DIR --depth -24 --center ROW COL --out OUT_DIR [--size-mm 6] [--workers 2] [--scan-only]

SCAN_DIR is a depthscan.py output folder (scan.json says which mesh); ROW, COL are pixels of its full-size depth_+NN.png.
Cuts that spot out of the levelled mesh, moves it to the depth, renders 61 layers and writes OUT_DIR/look.jpg:
top row = readers fused, back of the sheet, each reader; below = raw scan at -12..+12 layers. A fine net of cracks inside
the strokes at some layer is strong support for ink (see real_ink_looks_like_this.jpg: the PHerc1545 alpha, layers -2 to +2). No cracks proves
nothing: on known letters only 8 of 48 stroke crops showed any. Rule a shape out only when it follows a hole, tear, crease, mineral or mesh edge.
"""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.join(HERE, "..", "kit"); EXT = os.path.join(HERE, "..", "extract")
sys.path.insert(0, HERE); sys.path.insert(0, KIT); sys.path.insert(0, EXT); os.environ.setdefault("KIT", KIT)
READ = [("argus3", 0), ("argus3", -3), ("argus3", 3), ("reader4", 0), ("reader3", 0), ("reader5", 0)]    # reader5 last: about five times slower


def main():
    p = argparse.ArgumentParser(); p.add_argument("scan"); p.add_argument("--depth", type=int, required=True); p.add_argument("--center", nargs=2, type=int, required=True); p.add_argument("--out", required=True)
    p.add_argument("--size-mm", type=float, default=6); p.add_argument("--workers", type=int, default=2)
    p.add_argument("--scan-only", action="store_true", help="20 s: no readers, just the raw scan every 2 layers from -4 to +10 (cracks.jpg), outline = the depth scan's own ink"); a = p.parse_args()
    import numpy as np, cv2, tifffile
    from read_spot import level_mesh, job
    from depthscan import render
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    t0 = time.time(); J = json.load(open(f"{a.scan}/scan.json")); cfg = json.load(open(f"{KIT}/scrolls.json"))[J["key"]]; um = cfg["um_per_px"]; P = J["patch"]; src = f"{P}/mesh_full" if os.path.exists(f"{P}/mesh_full/x.tif") else f"{P}/mesh"
    W = f"/tmp/vc/confirm/{J['key']}_{os.path.basename(P)}_{a.depth:+03d}_{a.center[0]}_{a.center[1]}"; os.makedirs(W, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    h, w = tifffile.imread(f"{src}/x.tif").shape; up = J["levelled"]["px_per_mesh_step"]; level_mesh(src, f"{W}/all", (h * up / 2, w * up / 2), J["levelled"]["side_px"], 0, J["levelled"]["turn_deg"], J["levelled"]["flipped"])
    Q = np.stack([tifffile.imread(f"{W}/all/{k}.tif") for k in "xyz"], -1).astype(np.float64); Q[~(Q > 0).all(-1)] = np.nan
    N = np.cross(np.gradient(Q, axis=1), np.gradient(Q, axis=0)); N /= np.linalg.norm(N, axis=-1, keepdims=True); A = Q - a.depth * N
    n = int(np.ceil((a.size_mm + 2) * 500 / um / up)); r, c = [int(np.clip(round(v / up), n, s - n)) for v, s in zip(a.center, A.shape)]; A = A[r - n:r + n, c - n:c + n]; mid = A[n, n].round().tolist(); A[~np.isfinite(A).all(-1)] = -1
    m = f"{a.out}/mesh"; os.makedirs(m, exist_ok=True); [tifffile.imwrite(f"{m}/{k}.tif", A[..., i].astype(np.float32)) for i, k in enumerate("xyz")]; json.dump(json.load(open(f"{W}/all/meta.json")), open(f"{m}/meta.json", "w"))
    vol = f"{W}/stack.npy"
    if not os.path.exists(vol):
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}; env.update(LAYERS="61", LEVEL=str(cfg.get("render_level", 0)), COORD_SCALE=str(cfg.get("coord_scale", 1.0))); render(m, cfg["volume"], vol, W, env, a.workers, up)
    print("rendered, centre x y z", mid, round(time.time() - t0), "s", flush=True)
    if a.scan_only:
        v = np.load(vol, mmap_mode="r"); e = int(1000 / um); g0 = cv2.imread(f"{a.scan}/depth_{a.depth:+03d}.png", 0); k = v.shape[1] - 2 * e; y, x = (r - n) * up + e, (c - n) * up + e; ink = cv2.resize(g0[y:y + k, x:x + k], (900, 900)); T = []
        for s in (-4, -2, 0, 2, 4, 6, 8, 10):
            g = cv2.resize(np.asarray(v[30 - s, e:-e, e:-e]).astype(np.float32), (900, 900), interpolation=cv2.INTER_CUBIC); lo, hi = np.percentile(g, [1, 99.6]); g = ((g - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8)
            if s == -4: g = (g * .7).astype(np.uint8); cv2.drawContours(g, cv2.findContours((ink > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, 255, 2)
            cv2.putText(g, f"{a.depth + s:+d}", (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 3); T.append(cv2.copyMakeBorder(g, 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=255))
        cv2.imwrite(f"{a.out}/cracks.jpg", np.vstack([np.hstack(T[:4]), np.hstack(T[4:])]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("done", a.out, "bar: tile =", round(k * um / 1000, 1), "mm", round(time.time() - t0), "s"); return
    todo = [(vol, k, s, 0, 0, rev, f"{W}/{k}_{s}_{'written' if rev else 'back'}.npy") for k, s in READ for rev in (True, False)]; os.environ.update(OMP_NUM_THREADS="1", OMP_WAIT_POLICY="passive")
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex: list(ex.map(job, todo))
    e = int(1000 / um); v = np.load(vol, mmap_mode="r"); cut = np.s_[e:-e, e:-e]; sig = lambda q: 1 / (1 + np.exp(-q)); one = {}
    for j in todo: one.setdefault((j[5], j[1]), []).append(np.load(j[6]).astype(np.float32)[cut])
    one = {k: np.mean(q, 0) for k, q in one.items()}; names = list(dict.fromkeys(k for k, _ in READ)); fuse = {f: sig(np.mean([one[(f, k)] for k in names], 0)) for f in (True, False)}
    S = 620; T = []
    def tile(g, t): g = cv2.resize(g, (S, S), interpolation=cv2.INTER_CUBIC); g = cv2.copyMakeBorder(g, 30, 0, 0, 6, cv2.BORDER_CONSTANT, value=70); cv2.putText(g, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, 255, 2); L = int(1000 / um * S / (v.shape[2] - 2 * e)); cv2.line(g, (12, S + 14), (12 + L, S + 14), 255, 5); T.append(g)
    u8 = lambda g: (g * 255).round().astype(np.uint8)
    tile(u8(fuse[True]), "readers fused (bar 1 mm)"); tile(u8(fuse[False]), "back of the sheet")
    for k in names: tile(u8(sig(one[(True, k)])), k)
    for s in (-12, -9, -6, -3, 0, 3, 6, 9, 12):
        g = np.asarray(v[30 - s])[cut].astype(np.float32); lo, hi = np.percentile(g[g > 0], [.5, 99.7]); tile(((g - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8), f"scan {a.depth + s:+d}")
    T += [T[0] * 0] * (-len(T) % 5); cv2.imwrite(f"{a.out}/look.jpg", np.vstack([np.hstack(T[i:i + 5]) for i in range(0, len(T), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(dict(scan=os.path.abspath(a.scan), depth=a.depth, center=a.center, xyz=mid, size_mm=a.size_mm, readers=READ, seconds=round(time.time() - t0)), open(f"{a.out}/confirm.json", "w"), indent=1); print("done", round(time.time() - t0), "s")


if __name__ == "__main__": main()
