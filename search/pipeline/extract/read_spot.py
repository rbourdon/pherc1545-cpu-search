"""Read one located spot of a scroll as well as we know how (recipe and evidence: RECIPE.md in this folder).

read_spot.py PATCH_DIR --center ROW COL --size-mm 20 --out OUT_DIR [--recipe best|quick|full] [--workers 4]

PATCH_DIR is a sweep patch (mesh_full/ or mesh/ in tifxyz, meta.json with the scan's address). ROW, COL are pixels
of that patch's full-size ink maps. The spot's mesh is turned so that lines of constant scan height are level and
letters are right-reading, rendered again from the full scan (31 layers, no holes), read by several networks at
several depths on both faces, and the readings are averaged as logits. Writes to OUT_DIR:
  spot.jpg       ink, back of the sheet, reader agreement and scan side by side, with a 1 cm bar (2 mm on spots under 14 mm)
  ink.png        the fused reading of the written face (0 to 255 = 0 to 1)
  back.png       the same recipe on the other face: a control, nothing on it is writing
  agree.png      share of the readers that see ink there
  <name>/        the levelled tifxyz mesh the image was made from
  spot.json      what was run, and "fibre": which way the fibres run by depth (is this a written face? see fibre_test/README.md)
Which end of a scroll is the top is unknown until text is read: look at spot.jpg upside down too.
"""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
KIT = os.environ.get("KIT", os.path.join(HERE, "..", "kit")); sys.path.insert(0, KIT)
RECIPES = {   # (model, layers to shift the window, quarter turns, mirrored)
    "best": [("argus3", -2, 0, 0), ("argus3", 0, 0, 0), ("argus3", 2, 0, 0), ("reader5", 0, 0, 0)],
    "quick": [("argus3", 0, 0, 0), ("reader4", 0, 0, 0)],
    "full": [("argus3", -2, 0, 0), ("argus3", 0, 0, 0), ("argus3", 2, 0, 0), ("reader4", 0, 0, 0), ("reader3", 0, 0, 0), ("reader5", 0, 0, 0)],
}
WEIGHT = {"reader5": 2}      # Reader V5 counts double, every other reader once (RECIPE.md)
MARGIN_MM = 2.0


def level_mesh(src, dst, center, size_px, margin_px, turn=None, flip=False):
    """Cut the spot out of a tifxyz mesh as a new mesh with text lines level and right-reading. The mesh is resampled, not the
    image, so the scan is still sampled only once. turn=None takes the mean direction of scan height in the spot."""
    import cv2, numpy as np, tifffile
    s = json.load(open(f"{src}/meta.json"))["scale"][0]; up = int(round(1 / s)); G = [tifffile.imread(f"{src}/{a}.tif").astype(np.float32) for a in "xyz"]
    ok = (G[0] > 0) & (G[1] > 0) & (G[2] > 0); r, c = center[0] / up, center[1] / up; h = size_px / up / 2
    if turn is None:
        y0, y1, x0, x1 = [int(max(0, v)) for v in (r - h, r + h, c - h, c + h)]; z = np.where(ok, G[2], np.nan)[y0:y1, x0:x1]; gy, gx = np.gradient(z)
        turn = float(np.degrees(np.arctan2(np.nanmean(gy), np.nanmean(gx)))); turn = turn - 90 if turn > 0 else turn + 90     # the nearer of up and down
    n = int(np.ceil((size_px + 2 * margin_px) / up)); q = np.arange(n) - (n - 1) / 2; v, u = np.meshgrid(q, q, indexing="ij"); u = -u if flip else u
    t = np.radians(turn); mx, my = (c - .5 + u * np.cos(t) - v * np.sin(t)).astype(np.float32), (r - .5 + u * np.sin(t) + v * np.cos(t)).astype(np.float32)
    good = cv2.remap(ok.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0) > .999; os.makedirs(dst, exist_ok=True)
    for a, g in zip("xyz", G):
        o = cv2.remap(np.where(ok, g, 0), mx, my, cv2.INTER_LINEAR, borderValue=0); o[~good] = -1; tifffile.imwrite(f"{dst}/{a}.tif", o)
    json.dump({"scale": [s, s], "format": "tifxyz", "type": "seg", "uuid": os.path.basename(dst)}, open(f"{dst}/meta.json", "w"))
    return dict(turn_deg=round(turn, 1), flipped=flip, px_per_mesh_step=up, side_px=n * up, inside=round(float(good.mean()), 3))


def fibre(vol, r0, r1, c0, c1, reach=12, um=9.362):
    """Which way the papyrus fibres run, by depth, on a level page: log2 of (brightness change going down / going across). Above 0 = across the page, as on the
    written side of a roll; below 0 = up and down, as on the back half of the sheet. Depth is in layers, + = towards the written face. Evidence and limits: fibre_test/README.md"""
    import cv2, numpy as np
    m, out = vol.shape[0] // 2, {}
    for d in range(-min(reach, m), min(reach, m) + 1, 2):
        x = np.asarray(vol[m - d, r0:r1, c0:c1]).astype(np.float32); ok = cv2.erode((x > 20).astype(np.uint8), np.ones((7, 7))) > 0
        if ok.mean() < .3: continue
        g = cv2.GaussianBlur(np.minimum(x, 170), (0, 0), 1.5 * 9.362 / um); gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2, cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2; e = gx + gy
        k = np.minimum(1, np.percentile(e[ok], 90) / (e + 1e-6)) * ok; out[d] = round(float(np.log2(((gy * k).sum() + 1) / ((gx * k).sum() + 1))), 2)     # k: holes and minerals count no more than fibres
    return out


def job(a):
    vol, model, shift, k, m, rev, out = a
    if os.path.exists(out): return out, 0.0
    import numpy as np, torch, zoo
    torch.set_num_threads(1); t = time.time(); v = np.load(vol, mmap_mode="r")
    if job.__dict__.get("name") != model: job.net = None; job.net = zoo.load(model); job.name = model
    q = zoo.logits(job.net, v, shift, rev, k, m); np.save(out + ".tmp.npy", q.astype(np.float16)); os.replace(out + ".tmp.npy", out)
    return out, time.time() - t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("patch"); ap.add_argument("--center", nargs=2, type=int, required=True)
    ap.add_argument("--size-mm", type=float, default=20); ap.add_argument("--out", required=True); ap.add_argument("--recipe", default="best", choices=list(RECIPES))
    ap.add_argument("--turn", type=float, default=None, help="degrees to turn the page, instead of levelling by scan height")
    ap.add_argument("--scroll", default=None, help="key in kit/scrolls.json, for a mesh folder without meta.json")
    ap.add_argument("--written-only", action="store_true", help="skip the back of the sheet: half the time, for searching; read the back before believing anything")
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    import numpy as np, cv2
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    P = a.patch.rstrip("/"); meta = {"config": dict(json.load(open(f"{KIT}/scrolls.json"))[a.scroll], key=a.scroll)} if a.scroll else json.load(open(f"{P}/meta.json")); cfg = meta["config"]; um = cfg["um_per_px"]; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    key = cfg.get("key", cfg["scroll"]); src = f"{P}/mesh_full" if os.path.exists(f"{P}/mesh_full/x.tif") else f"{P}/mesh"; side = meta.get("side")
    if not side:
        import side as S; side = S.side(cfg, src)
    W = f"/tmp/vc/spots/{key}_{os.path.basename(P)}_{a.center[0]}_{a.center[1]}_{a.size_mm:g}" + ("" if a.turn is None else f"_{a.turn:g}"); name = os.path.basename(W); os.makedirs(W, exist_ok=True)
    size, margin = int(a.size_mm * 1000 / um), int(MARGIN_MM * 1000 / um)
    lev = level_mesh(src, f"{a.out}/{name}", a.center, size, margin, a.turn, flip=side["mirrored"])   # flipping also turns the normal around, so the written face is always the reverse run
    vol = f"{W}/stack.npy"
    if not os.path.exists(vol):
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(LAYERS="31", LEVEL=str(cfg.get("render_level", 0)), CACHE=f"/tmp/vc/ct_{key}", COORD_SCALE=str(cfg.get("coord_scale", 1.0)))
        subprocess.run([sys.executable, "-I", f"{KIT}/render_seg.py", f"{a.out}/{name}", cfg["volume"], vol], env=env, check=True)
    print("rendered", lev, round(time.time() - t0), "s", flush=True)
    FACES = ("written",) if a.written_only else ("written", "back")
    todo = [(vol, m, s, k, f, d == "back", f"{W}/{m}_{s}_{k}{f}_{d}.npy") for d in FACES for m, s, k, f in RECIPES[a.recipe]]
    todo = [j[:5] + (not j[5],) + j[6:] for j in todo]        # written = reverse (see above)
    todo.sort(key=lambda j: (j[1] != "reader5", j[1]))         # the slow reader first
    os.environ.update(OMP_NUM_THREADS="1", OMP_WAIT_POLICY="passive")
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        for f, s in ex.map(job, todo): print(os.path.basename(f), round(s), "s", flush=True)
    ct = np.load(vol, mmap_mode="r")[15]; ok = cv2.erode((ct > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; m0 = (ct.shape[0] - size) // 2; cut = np.s_[m0:m0 + size, m0:m0 + size]; ok = ok[cut]
    sig = lambda q: 1 / (1 + np.exp(-q)); by = {d: {} for d in FACES}
    for j in todo: by[j[-1].rsplit("_", 1)[1][:-4]].setdefault(j[1], []).append(np.load(j[-1]).astype(np.float32)[cut])
    one = {d: {n: np.mean(q, 0) for n, q in by[d].items()} for d in by}                       # the depths of one reader are averaged first
    fuse = lambda q: sig(sum(WEIGHT.get(n, 1) * g for n, g in q.items()) / sum(WEIGHT.get(n, 1) for n in q)) * ok
    ink = fuse(one["written"]); back = np.zeros_like(ink) if a.written_only else fuse(one["back"])
    lim = {n: .5 if a.written_only else np.percentile(sig(one["back"][n])[ok], 98) for n in one["written"]}      # a reader "sees ink" above the brightest 2 % of its own reading of the back
    votes = np.mean([sig(q) > lim[n] for n, q in one["written"].items()], 0) * ok
    for n, g in (("ink", ink), ("back", back), ("agree", votes)): cv2.imwrite(f"{a.out}/{n}.png", (g * 255).round().astype(np.uint8))
    lo, hi = np.percentile(ink[ok], [50, 99.5]); hi = max(hi, .2); bar = 10 if a.size_mm >= 14 else 2; L = int(round(bar * 1e3 / um)); tiles = []       # 1 cm bar, 2 mm on small spots
    ctv = ct[cut].astype(np.float32); c0, c1 = np.percentile(ctv[ok], [1, 99])
    for n, g in (("ink", (ink - lo) / (hi - lo)), ("back of the sheet: not read" if a.written_only else "back of the sheet (control)", (back - lo) / (hi - lo)), ("readers that agree", votes), ("scan", (ctv - c0) / (c1 - c0))):
        u = cv2.copyMakeBorder((np.clip(g, 0, 1) * 255).astype(np.uint8), 60, 0, 0, 12, cv2.BORDER_CONSTANT, value=70); cv2.putText(u, n + (f", bar {bar} mm" if n == "ink" else ""), (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 2)
        cv2.line(u, (size - 30 - L, size + 30), (size - 30, size + 30), 255, 6); tiles.append(u)
    cv2.imwrite(f"{a.out}/spot.jpg", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    V = np.load(vol, mmap_mode="r"); half = int(1500 / um); mid = m0 + size // 2; fib = {"middle 3 mm": fibre(V, mid - half, mid + half, mid - half, mid + half, um=um), "whole spot": fibre(V, m0, m0 + size, m0, m0 + size, um=um)}
    near = [v for d, v in fib["middle 3 mm"].items() if abs(d) <= 3]; fib["at the page"] = max(near) if near else None      # known text: 9 of 315 windows at or below -0.29
    print("fibres at the page, middle 3 mm:", fib["at the page"], "(above 0 = across, the written side)", flush=True)
    json.dump(dict(patch=P, mesh=os.path.basename(src), center=a.center, size_mm=a.size_mm, um_per_px=um, volume=cfg["volume"], side=side, levelled=lev, recipe=a.recipe,
                   readings=RECIPES[a.recipe], weight={j[1]: WEIGHT.get(j[1], 1) for j in todo}, ink_p995=round(float(np.percentile(ink[ok], 99.5)), 3), back_p995=round(float(np.percentile(back[ok], 99.5)), 3), fibre=fib,
                   seconds=round(time.time() - t0)), open(f"{a.out}/spot.json", "w"), indent=1)


if __name__ == "__main__": main()
