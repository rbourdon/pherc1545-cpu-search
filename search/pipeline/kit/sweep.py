"""Sweep one Herculaneum scroll on CPU: pick seeds on its surface map, grow a patch from each with the
official VC3D grower, render it from the CT volume, run community ink models both ways, score windows
with the legibility proxy, and save small previews.

Usage: python -I sweep.py SCROLL_KEY --patches N [--seed-start K]
Env: KIT (this folder), WORK (local scratch, default /tmp/vc/sw), OUT (results root),
     ROOTFS (unpacked VC3D image), PY (venv python), VILLA_SRC.
Results: OUT/SCROLL_KEY/<patch id>/ with meta.json, mesh/, previews and full-size ink PNGs.
"""
import argparse, json, os, random, shutil, subprocess, sys, time, urllib.request, concurrent.futures as cf
import numpy as np

KIT = os.environ.get("KIT", os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WORK", "/tmp/vc/sw")
OUT = os.environ.get("OUT", "/tmp/vc/repo/sweeps")
ROOTFS = os.environ.get("ROOTFS", "/tmp/vc/vcimg/rootfs")
PY = os.environ.get("PY", sys.executable)
MODELS = json.loads(os.environ.get("MODELS", json.dumps({
    "reader-v4": "/tmp/vc/hf/domenicor046__reader-v4/reader-v4.pth",
    "argus-v3": "/tmp/vc/hf/ruiconte__argus-v3/argus-v3.pth"})))
R_NG = 1100        # normal-grid half-width around the seed, in surface-map voxels
GENERATIONS = int(os.environ.get("GENERATIONS", 60))
# To run several sweeps on one machine, give each its own TAG (scratch folders) and WORK. One grower thread
# is as fast as four, so four sweeps with GROW_THREADS=1 THREADS=1 finish about four times the patches.
TAG = os.environ.get("TAG", "")
GROW_THREADS = int(os.environ.get("GROW_THREADS", os.cpu_count()))
GROW_CACHE = int(os.environ.get("GROW_CACHE", 3000000000))
NG_GB, CT_GB = float(os.environ.get("NG_GB", 12)), float(os.environ.get("CT_GB", 8))
# "sheet" (default): seeds in clean areas, growth started from a patch lying on the sheet, off-sheet parts blanked
# (sheetgrow.py). "random": the first version, whose meshes mostly cut across wraps.
SEED_MODE = os.environ.get("SEEDS", "sheet")
MIN_KEPT_CM2 = float(os.environ.get("MIN_KEPT_CM2", 1.0))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sheetgrow():
    if KIT not in sys.path: sys.path.insert(0, KIT)
    import sheetgrow as G
    return G


def zarr_arr(url, level):
    import zarr
    return zarr.open_array(store=zarr.storage.FsspecStore.from_url(f"{url}/{level}", read_only=True), mode="r")


def pick_seeds(cfg, n, rng):
    """Stratified seeds on sheet voxels: z bands x radius bands x random angle, refined at level 0.
    Seeds must sit well inside the masked CT volume (level-4 check), or the render comes out empty."""
    s3 = zarr_arr(cfg["surface"], 3); s0 = zarr_arr(cfg["surface"], 0)
    v4 = np.asarray(zarr_arr(cfg["volume"].rstrip("/"), 4)[:])            # coarse CT, 1/16 scale
    lvl = cfg.get("render_level", 0); f4 = 16 // (2 ** lvl)              # surface L0 voxel -> volume L4 voxel
    def inside(z, y, x, r=12):
        zz, yy, xx = z // f4, y // f4, x // f4
        blk = v4[max(zz - r // 2, 0):zz + r // 2, max(yy - r, 0):yy + r, max(xx - r, 0):xx + r]
        return blk.size > 0 and (blk > 0).mean() > 0.92
    Z3 = s3.shape[0]
    zs = np.linspace(0.12, 0.88, 7)
    slabs = {}
    for zf in zs:
        z = int(zf * Z3); sl = np.asarray(s3[z]) > 0
        pts = np.argwhere(sl)
        if len(pts) < 200: continue
        c = np.median(pts, 0); r = np.hypot(*(pts - c).T); slabs[z] = (pts, c, r)
    cands = []
    for z, (pts, c, r) in slabs.items():
        rmax = np.percentile(r, 99)
        for rb in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9):
            sel = np.where(np.abs(r / rmax - rb) < 0.05)[0]
            rng.shuffle(sel)
            for j in sel[:40]:
                y3, x3 = pts[j]
                if inside(z * 8 + 4, y3 * 8 + 4, x3 * 8 + 4):
                    cands.append((z, pts[j], rb)); break
    rng.shuffle(cands)
    seeds = []
    for z3, (y3, x3), rb in cands:
        z0, y0, x0 = z3 * 8 + 4, y3 * 8 + 4, x3 * 8 + 4
        h = 24
        blk = np.asarray(s0[max(z0 - h, 0):z0 + h, max(y0 - h, 0):y0 + h, max(x0 - h, 0):x0 + h]) > 0
        p = np.argwhere(blk)
        if not len(p): continue
        q = p[((p - h) ** 2).sum(1).argmin()]
        seeds.append({"x": int(max(x0 - h, 0) + q[2]), "y": int(max(y0 - h, 0) + q[1]), "z": int(max(z0 - h, 0) + q[0]), "radius_frac": rb})
        if len(seeds) >= n: break
    return seeds


def mesh_inside_fraction(cfg, mesh_dir):
    """Share of mesh points whose coarse CT voxel is inside the scan mask (cheap check before rendering)."""
    import tifffile
    v4 = zarr_arr(cfg["volume"].rstrip("/"), 4); f4 = 16 // (2 ** cfg.get("render_level", 0))
    P = np.stack([tifffile.imread(f"{mesh_dir}/{c}.tif") for c in "xyz"], -1)[::8, ::8].reshape(-1, 3)
    P = P[(P > 0).all(1)]
    if not len(P): return 0.0
    q = (P // f4).astype(int)
    lo = q.min(0); hi = q.max(0) + 1
    blk = np.asarray(v4[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]])
    return float((blk[q[:, 2] - lo[2], q[:, 1] - lo[1], q[:, 0] - lo[0]] > 0).mean())


def fetch_normals(cfg, seed, ngdir):
    os.makedirs(ngdir, exist_ok=True)
    for d in ("xy", "xz", "yz"): os.makedirs(f"{ngdir}/{d}", exist_ok=True)
    if not os.path.exists(f"{ngdir}/metadata.json"):
        urllib.request.urlretrieve(cfg["normals"] + "/metadata.json", f"{ngdir}/metadata.json")
    sh = zarr_arr(cfg["surface"], 0).shape
    jobs = [("xy", i) for i in range(max(seed["z"] - R_NG, 0), min(seed["z"] + R_NG, sh[0]))]
    jobs += [("xz", i) for i in range(max(seed["y"] - R_NG, 0), min(seed["y"] + R_NG, sh[1]))]
    jobs += [("yz", i) for i in range(max(seed["x"] - R_NG, 0), min(seed["x"] + R_NG, sh[2]))]
    def get(j):
        d, i = j; f = f"{ngdir}/{d}/{i:06d}.grid"
        if os.path.exists(f): return 0
        for t in range(4):
            try:
                b = urllib.request.urlopen(f"{cfg['normals']}/{d}/{i:06d}.grid", timeout=60).read()
                open(f + ".tmp", "wb").write(b); os.replace(f + ".tmp", f); return len(b)
            except urllib.error.HTTPError as e:
                if e.code == 404: return 0
                time.sleep(2)
            except Exception:
                time.sleep(2)
        return -1
    with cf.ThreadPoolExecutor(32) as ex:
        r = list(ex.map(get, jobs))
    return sum(x for x in r if x > 0), sum(x < 0 for x in r)


def prune_dir(path, max_gb):
    files = []
    for dp, _, fn in os.walk(path):
        for f in fn:
            p = os.path.join(dp, f); st = os.stat(p); files.append((st.st_atime, st.st_size, p))
    tot = sum(f[1] for f in files)
    for _, sz, p in sorted(files):
        if tot < max_gb * 1e9: break
        os.remove(p); tot -= sz


def grow(cfg, seed, ngdir, outdir):
    """Run vc_grow_seg_from_seed inside the unpacked VC3D image."""
    # The grower runs chrooted, so the normal grids (ngdir) live inside the rootfs at /work/ng_<key>.
    work_in = f"{ROOTFS}/work"; os.makedirs(work_in, exist_ok=True)
    params = {"mode": "seed", "cache_size": GROW_CACHE, "generations": GENERATIONS, "thread_limit": GROW_THREADS,
              "min_area_cm": 0.0, "normal_grid_path": f"/work/ng_{cfg['key']}{TAG}"}
    pdir = f"{work_in}/params_{cfg['key']}{TAG}.json"; json.dump(params, open(pdir, "w"))
    tdir = f"/work/out_{cfg['key']}{TAG}"; shutil.rmtree(ROOTFS + tdir, ignore_errors=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env.update({"SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt", "HOME": "/work"})
    cmd = ["chroot", ROOTFS, "/usr/local/bin/vc_grow_seg_from_seed", "-v", cfg["surface"], "-t", tdir,
           "-p", f"/work/params_{cfg['key']}{TAG}.json"]
    if SEED_MODE == "sheet":
        G = sheetgrow(); start = f"seedpatch_{cfg['key']}{TAG}"
        shutil.rmtree(f"{work_in}/{start}", ignore_errors=True); log("seed patch", G.seed_patch(cfg, seed, f"{work_in}/{start}"))
        cmd += ["--resume", f"/work/{start}", "--resume-opt", "global", "--skip-overlap-check"]
    else:
        cmd += ["--seed", str(seed["x"]), str(seed["y"]), str(seed["z"])]
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    segs = os.listdir(ROOTFS + tdir) if os.path.isdir(ROOTFS + tdir) else []
    if not segs:
        raise RuntimeError("grow failed: " + (r.stderr or r.stdout)[-800:])
    src = f"{ROOTFS}{tdir}/{segs[0]}"
    shutil.copytree(src, f"{outdir}/mesh", dirs_exist_ok=True)
    return round(time.time() - t, 1)


def stretch(a, lo=60, hi=99.5):
    v = a[a > 0]
    if v.size < 100: return a
    l, h = np.percentile(v, [lo, hi])
    return (np.clip((a.astype(np.float32) - l) / max(h - l, 1), 0, 1) * 255).astype(np.uint8)


def legibility(img_u8, um_per_px, model):
    """Max legibility-proxy score over ~1 cm windows (LimeGS/herculaneum-legibility-proxy-v5 preprocessing)."""
    import torch
    from PIL import Image
    size = round(9830.0 / um_per_px); stride = size // 2
    H, W = img_u8.shape; best = []
    for y in range(0, H - size + 1, stride):
        for x in range(0, W - size + 1, stride):
            w = img_u8[y:y + size, x:x + size]
            if np.count_nonzero(w > 10) <= 50: continue
            f = w.astype(np.float32); act = f[f > 10]
            if act.size > 50:
                lo, hi = np.percentile(act, [2, 99.5]); f = np.clip((f - lo) / max(hi - lo, 1e-6), 0, 1)
            else:
                f = f / 255.0
            p = np.asarray(Image.fromarray((f * 255).astype(np.uint8)).resize((160, 160), Image.Resampling.BILINEAR), np.float32) / 255
            with torch.inference_mode():
                s = torch.sigmoid(model(torch.from_numpy(p)[None, None].repeat(1, 3, 1, 1))).item()
            best.append((s, x, y))
    best.sort(reverse=True)
    return [{"score": round(s, 4), "x": x, "y": y, "size": size} for s, x, y in best[:5]]


def rhythm_score(img, um, npz_path, win_mm=14.4):
    """Label-free line-rhythm score (see rhythm.py). Saves window spectra so patches can be pooled per scroll."""
    sys.path.insert(0, KIT)
    import rhythm as R
    from scipy import ndimage
    win = int(round(win_mm * 1000 / um)); valid = ndimage.binary_erosion(img > 0, iterations=32)
    F = R.highpass(img, valid, int(round(2340 / um)))
    S, O, _ = R.window_spectra(F, valid, win, win // 4, min_valid=0.85)
    So, _, _ = R.window_spectra(F, valid, win, win // 4, axis=1, min_valid=0.85)
    np.savez_compressed(npz_path, S=S.astype(np.float32), So=So.astype(np.float32), origins=O, um=um, win=win)
    if len(S) == 0:
        return {"n": 0}
    f_mm = R.freqs_per_mm(um); m = S.mean(0); s, f = R.band_snr(m, f_mm)
    # a real line pitch is a local peak; a maximum on the band edge usually means a sloping background
    wide = np.where((f_mm >= 1 / 10) & (f_mm <= 1 / 2.5))[0]; k = wide[np.argmax(m[wide])]
    return {"n": len(S), "pooled": round(float(s), 2), "pitch_mm": round(1 / float(f), 2),
            "wide_peak_mm": round(1 / float(f_mm[k]), 2), "peak_interior": bool(1 / 6.5 < f_mm[k] < 1 / 3.0 and k not in (wide[0], wide[-1])),
            "pooled_orth": round(float(R.band_snr(So.mean(0), f_mm)[0]), 2) if len(So) else None}


def load_legib():
    import torch, torchvision
    m = torchvision.models.resnet18(weights=None); m.fc = torch.nn.Linear(512, 1)
    m.load_state_dict(torch.load(os.environ.get("LEGIB", "/tmp/vc/hf/legib/final.pt"), map_location="cpu", weights_only=True))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key"); ap.add_argument("--patches", type=int, default=4); ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--rng", type=int, default=1)
    a = ap.parse_args()
    cfg = json.load(open(f"{KIT}/scrolls.json"))[a.key]; cfg["key"] = a.key
    out_root = f"{OUT}/{a.key}"; os.makedirs(out_root, exist_ok=True)
    ngdir = f"{ROOTFS}/work/ng_{a.key}{TAG}"; ctdir = f"{WORK}/ct_{a.key}{TAG}"; os.makedirs(ctdir, exist_ok=True)
    sheet = SEED_MODE == "sheet"; seeds_file = f"{out_root}/seeds{'_sheet' if sheet else ''}.json"
    if os.path.exists(seeds_file):
        seeds = json.load(open(seeds_file))
    else:
        seeds = sheetgrow().select_seeds(cfg) if sheet else pick_seeds(cfg, 60, np.random.default_rng(a.rng))
        txt = json.dumps(seeds, indent=0); open(seeds_file, "w").write(txt)
    log("seeds", len(seeds))
    legib = load_legib()
    from PIL import Image
    for i in range(a.seed_start, min(a.seed_start + a.patches, len(seeds))):
        seed = seeds[i]; pid = f"{'s' if sheet else 'p'}{i:03d}_z{seed['z']}_y{seed['y']}_x{seed['x']}"; pdir = f"{out_root}/{pid}"
        if os.path.exists(f"{pdir}/meta.json"): continue
        os.makedirs(pdir, exist_ok=True); meta = {"scroll": a.key, "seed": seed, "config": cfg}
        try:
            t = time.time(); mb, fail = fetch_normals(cfg, seed, ngdir); meta["normals_s"] = round(time.time() - t, 1)
            log(pid, "normals MB", round(mb / 1e6), "fail", fail)
            meta["grow_s"] = grow(cfg, seed, ngdir, pdir)
            mm = json.load(open(f"{pdir}/mesh/meta.json")); meta["area_vx2"] = mm.get("area_vx2"); meta["bbox"] = mm.get("bbox")
            meta["area_cm2"] = round((mm.get("area_vx2") or 0) * (cfg["um_per_px"] * 1e-4) ** 2, 2)
            log(pid, "grown", meta["area_cm2"], "cm2 in", meta["grow_s"], "s")
            meta["inside_mask"] = round(mesh_inside_fraction(cfg, f"{pdir}/mesh"), 3)
            if meta["inside_mask"] < 0.8:
                raise RuntimeError(f"mesh mostly outside the scan mask ({meta['inside_mask']})")
            if sheet:
                meta["sheet"] = sheetgrow().apply_mask(cfg, f"{pdir}/mesh", workers=GROW_THREADS); log(pid, "sheet", meta["sheet"])
                if meta["sheet"]["kept_cm2"] < MIN_KEPT_CM2:
                    raise RuntimeError(f"too little of the mesh follows one sheet ({meta['sheet']['kept_cm2']} cm2)")
            env = dict(os.environ, LEVEL=str(cfg["render_level"]), CACHE=ctdir, LAYERS="25")
            t = time.time()
            subprocess.run([PY, "-I", f"{KIT}/render_seg.py", f"{pdir}/mesh", cfg["volume"], f"{WORK}/render_{a.key}{TAG}.npy"], env=env, check=True, capture_output=True)
            meta["render_s"] = round(time.time() - t, 1)
            vol = np.load(f"{WORK}/render_{a.key}{TAG}.npy", mmap_mode="r")
            Image.fromarray(np.asarray(vol[12])).save(f"{pdir}/ct_mid.jpg", quality=85)
            meta["inks"] = {}
            for name, ck in MODELS.items():
                r = subprocess.run([PY, "-I", f"{KIT}/inkrun.py", f"{WORK}/render_{a.key}{TAG}.npy", ck, f"{pdir}/ink_{name}", "--direction", "both"],
                                   capture_output=True, text=True)
                line = [l for l in r.stdout.splitlines() if l.startswith("{")]
                meta["inks"][name] = json.loads(line[-1]) if line else {"error": r.stderr[-500:]}
                for d in ("forward", "reverse"):
                    f = f"{pdir}/ink_{name}_{d}.png"
                    if not os.path.exists(f): continue
                    im = np.array(Image.open(f))
                    meta["inks"][name][d + "_legib"] = legibility(im, cfg["um_per_px"], legib)
                    meta["inks"][name][d + "_rhythm"] = rhythm_score(im, cfg["um_per_px"], f"{pdir}/rhythm_{name}_{d}.npz")
                    s = stretch(im); Image.fromarray(s).resize((s.shape[1] // 2, s.shape[0] // 2)).save(f"{pdir}/prev_{name}_{d}.jpg", quality=85)
            log(pid, "ink", {n: [v.get(d + "_legib", [{}])[0].get("score") for d in ("forward", "reverse")] for n, v in meta["inks"].items()})
        except Exception as e:
            meta["error"] = str(e)[-1500:]; log(pid, "ERROR", meta["error"][-300:])
        json.dump(meta, open(f"{pdir}/meta.json", "w"), indent=1)
        if meta.get("inks"):
            try:   # level the text lines, rescore the rhythm and write upright previews (upright.py)
                sys.path.insert(0, KIT); import upright; upright.run(pdir); log(pid, "upright done")
            except Exception as e:
                log(pid, "upright failed", str(e)[-300:])
            try:   # which direction faces the written side, and how much more ink it shows than the back (side.py)
                import side; log(pid, "side", side.update(cfg, pdir))
            except Exception as e:
                log(pid, "side failed", str(e)[-300:])
        prune_dir(ngdir, NG_GB); prune_dir(ctdir, CT_GB)


if __name__ == "__main__":
    main()
