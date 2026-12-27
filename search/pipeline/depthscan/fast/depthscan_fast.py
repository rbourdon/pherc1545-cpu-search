"""Search several wraps of a scroll from one traced patch.

depthscan.py PATCH_DIR --key SCROLL --out OUT_DIR [--reach 48] [--step 12] [--workers 4] [--overlap 0.5] [--skip-zero]

In tightly packed scrolls the wraps lie nearly parallel, so one mesh, pushed in and out along its normal, crosses its neighbours too.
The patch's mesh (mesh_full, no holes) is turned level and right-reading (extract/read_spot.py), rendered with enough layers to cover
+-reach voxels, and argus-v3 reads the written face at every step. Positive depth = towards the written face, which is inward here.
Writes OUT_DIR/depth_+NN.png (ink, 0-255 = 0-1), ct_+NN.jpg (raw scan at that depth), sheet.jpg (all depths; grey haze = the mesh cuts across the wraps there, ignore strokes in it) and scan.json.
"fibres" on the sheet and "fibre", "written_faces" in scan.json: above 0 = fibres across the page, as on the written side. Look first at depths near a written face.
It finds places to look at, nothing more: confirm a shape by reading it with several readers (read_spot.py) and by cracks in the raw scan.
"""
import argparse, json, os, subprocess, sys, time
HERE = '/tmp/vc/repo/depthscan'; KIT = os.path.join(HERE, "..", "kit"); EXT = os.path.join(HERE, "..", "extract")
sys.path.insert(0, KIT); sys.path.insert(0, EXT); os.environ.setdefault("KIT", KIT)


class Keep:
    """A layer stack whose windows come back as zeros where they touch no kept pixel, so inkrun.run skips them; other windows are untouched."""
    def __init__(self, st, m): self.st, self.m, self.shape = st, m, st.shape
    def __getitem__(self, k): c = self.st[k]; return c if self.m[k[1:]].any() else c * 0


def read(a):
    vol, s, out, overlap, *msk = a       # optional mask (sheet cells): 256 px tiles that touch no kept cell are not read and stay 0
    import numpy as np, torch, zoo, cv2
    torch.set_num_threads(1); t = time.time()
    if not hasattr(read, "net"):       # same weights in OpenVINO bf16 (AMX): 1.6 times faster than torch bf16 here, largest difference from float32 0.007 on test tiles
        sys.path.append("/tmp/vc/ovlib"); sys.path.append("/tmp/vc/repo/depthscan/fast"); import openvino as ov, inkrun, fastnorm
        C = ov.Core().compile_model("/tmp/vc/argus3_logits.xml", "CPU", {"INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": 1, "INFERENCE_PRECISION_HINT": "bf16", "ENABLE_CPU_PINNING": False})
        inkrun.robust_norm = fastnorm.robust_norm; read.net = type("N", (), {})(); read.net.D = 17
        def raw(st, f, b): g = st.shape[0] // 2 - 8; return inkrun.run(np.ascontiguousarray(st[g:g + 17]) if read.keep is None else Keep(st[g:g + 17], read.keep), lambda x: torch.from_numpy(C(x.numpy())[0]).float(), 17, 256, max(1, int(256 * f)), b)[0]
        read.net.raw = raw
    v = np.load(vol, mmap_mode="r"); c = v.shape[0] // 2 - s; st = np.ascontiguousarray(v[c - read.net.D // 2:c + read.net.D // 2 + 1][::-1])
    read.keep = None if not msk else cv2.resize(msk[0].astype(np.uint8), st.shape[:0:-1], interpolation=cv2.INTER_NEAREST) > 0
    q = read.net.raw(st, 1 - overlap, 1); cv2.imwrite(out, (np.clip(q, 0, 1) * 255).round().astype(np.uint8)); return s, round(time.time() - t)


def render(mesh, url, vol, W, env, n, up, pad=3):
    """kit/render_seg.py on n strips of the mesh at once; each strip has pad extra mesh rows, cut off again, so the result is the same."""
    import numpy as np, tifffile, shutil
    G = {k: tifffile.imread(f"{mesh}/{k}.tif") for k in "xyz"}; H = G["x"].shape[0]; cut = np.linspace(0, H, n + 1).astype(int); jobs = []
    for i in range(n):
        lo, hi = max(cut[i] - pad, 0), min(cut[i + 1] + pad, H); d = f"{W}/strip{i}"; os.makedirs(d, exist_ok=True); shutil.copy(f"{mesh}/meta.json", d)
        for k in "xyz": tifffile.imwrite(f"{d}/{k}.tif", G[k][lo:hi])
        jobs.append((lo, d, subprocess.Popen([sys.executable, "-I", f"{KIT}/render_seg.py", d, url, f"{d}/v.npy"], env={**env, "CACHE": f"{d}/ct", "OMP_NUM_THREADS": "1"}, stdout=subprocess.DEVNULL)))
    if any([j[2].wait() for j in jobs]): raise SystemExit("render failed")
    out = np.lib.format.open_memmap(f"{vol}.tmp.npy", mode="w+", dtype=np.uint8, shape=(int(env["LAYERS"]), H * up, G["x"].shape[1] * up))
    for i, (lo, d, _) in enumerate(jobs): out[:, cut[i] * up:cut[i + 1] * up] = np.load(f"{d}/v.npy", mmap_mode="r")[:, (cut[i] - lo) * up:(cut[i + 1] - lo) * up]; shutil.rmtree(d)
    out.flush(); del out; os.replace(f"{vol}.tmp.npy", vol)


def guard(cfg, mesh, W, D):
    """Per depth: does the shifted mesh lie on a surface-map sheet, and does it run parallel to the sheets there? Where it does not, the
    reading cuts across wraps and edges show up as bright straight strokes. Returns {depth: (share on a sheet, share parallel, parallel map)}."""
    import numpy as np, tifffile, shutil, sheetgrow; from scipy import ndimage
    P = np.stack([tifffile.imread(f"{mesh}/{k}.tif") for k in "xyz"], -1).astype(np.float64); ok = (P > 0).all(-1); Q = np.where(ok[..., None], P, np.nan)
    N = np.cross(np.gradient(Q, axis=1), np.gradient(Q, axis=0)); N /= np.linalg.norm(N, axis=-1, keepdims=True); R = {}
    for s in D:
        d = f"{W}/shift"; os.makedirs(d, exist_ok=True); A = Q - s * N; A[~np.isfinite(A).all(-1)] = -1; shutil.copy(f"{mesh}/meta.json", d)
        for i, k in enumerate("xyz"): tifffile.imwrite(f"{d}/{k}.tif", A[..., i].astype(np.float32))
        on, ang, v = sheetgrow.sheet_mask(cfg, d); core = ndimage.binary_erosion(v); p = core & (ang < 25)
        w = ndimage.uniform_filter(core.astype(np.float32), 5) + 1e-6; R[s] = (round(float(on[core].mean()), 2), round(float(p[core].mean()), 2), v & (ndimage.uniform_filter(p.astype(np.float32), 5) / w > .6))
    return R


def fibres(v, D, out=None, step=3, block=50):
    """Which way the papyrus fibres run, by depth: log2 of (brightness change going down the page / going across it). Rolls were written on the face whose
    fibres run across the page, so a written face is a depth where this peaks above 0. Page averages, plus a map in blocks (fibre.npz: V[depth, row, col], NaN = holes).
    Use it to pick depths. It is too noisy to judge one mark: the known upsilon gave -0.07 here. Evidence: extract/fibre_test/README.md, sweeps/PHerc0826/row_s007/NOTES.md."""
    import numpy as np, cv2
    c = v.shape[0] // 2; dd = list(range(min(D), max(D) + 1, step)); M = []
    for s in dd:
        x = np.asarray(v[c - s - 1:c - s + 2]).astype(np.float32).mean(0); med = np.median(x[x > 0][::97]) if (x > 0).any() else 1; ok = cv2.erode((x > .45 * med).astype(np.uint8), np.ones((9, 9))).astype(np.float32)
        g = cv2.GaussianBlur(np.minimum(x, 1.6 * med), (0, 0), 1.5); a = cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 * ok; b = cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2 * ok; e = a + b; t = np.percentile(e[ok > 0][::50], 90) if ok.any() else 1; k = np.minimum(1, t / (e + 1e-6))
        r = lambda q: cv2.resize(cv2.blur(q, (400, 300)), None, fx=1 / block, fy=1 / block, interpolation=cv2.INTER_AREA)
        m = np.log2((r(b * k) + 1) / (r(a * k) + 1)); m[r(ok) < .4] = np.nan; M.append(m)
    M = np.stack(M); good = np.isfinite(M).mean(0) > .7; f = [float(np.nanmean(m[good])) if good.any() else 0. for m in M]
    if out: np.savez_compressed(out, V=M.astype(np.float16), depth=dd, block=block)
    n = max(1, round(6 / step)); face = [d for i, d in enumerate(dd) if f[i] > .05 and f[i] == max(f[max(0, i - n):i + n + 1])]
    return {d: round(q, 2) for d, q in zip(dd, f)}, face


def main():
    p = argparse.ArgumentParser(); p.add_argument("patch"); p.add_argument("--key", required=True); p.add_argument("--out", required=True); p.add_argument("--reach", type=int, default=48)
    p.add_argument("--step", type=int, default=12); p.add_argument("--workers", type=int, default=4); p.add_argument("--overlap", type=float, default=.5); p.add_argument("--skip-zero", action="store_true"); a = p.parse_args()
    import numpy as np, cv2, tifffile, side
    from read_spot import level_mesh
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    t0 = time.time(); P = a.patch.rstrip("/"); cfg = json.load(open(f"{KIT}/scrolls.json"))[a.key]; src = f"{P}/mesh_full" if os.path.exists(f"{P}/mesh_full/x.tif") else f"{P}/mesh"
    sd = {k: (v.item() if hasattr(v, "item") else v) for k, v in side.side(cfg, f"{P}/mesh").items()}; name = os.path.basename(P); W = f"/tmp/vc/depthscan/{a.key}_{name}"; os.makedirs(W, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    h, w = tifffile.imread(f"{src}/x.tif").shape; up = round(1 / json.load(open(f"{src}/meta.json"))["scale"][0]); ctr = (h * up / 2, w * up / 2)
    turn = level_mesh(src, f"{W}/mesh", ctr, h * up, 0, None, sd["mirrored"])["turn_deg"]; r = np.radians(turn)
    lev = level_mesh(src, f"{W}/mesh", ctr, int(h * up * (abs(np.cos(r)) + abs(np.sin(r)))), 0, turn, sd["mirrored"]); vol = f"{W}/stack.npy"; L = 2 * (a.reach + 12) + 1
    if not os.path.exists(vol):
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}; env.update(LAYERS=str(L), LEVEL=str(cfg.get("render_level", 0)), COORD_SCALE=str(cfg.get("coord_scale", 1.0)))
        sys.path.insert(0, f"{KIT}/fast_render"); import fast_render; fast_render.render(f"{W}/mesh", cfg["volume"], vol, L, up, 4)
    v = np.load(vol, mmap_mode="r"); D = [s for s in range(-a.reach, a.reach + 1, a.step) if s or not a.skip_zero]; print("rendered", v.shape, lev, round(time.time() - t0), "s", flush=True)
    for s in D:
        g = np.asarray(v[L // 2 - s - 1:L // 2 - s + 2]).astype(np.float32).mean(0); lo, hi = np.percentile(g[g > 0], [.5, 99.7]); cv2.imwrite(f"{a.out}/ct_{s:+03d}.jpg", ((g - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if os.path.isdir("/tmp/vc/slices"):      # keep the raw scan every 2 layers for crack checks, if this folder exists
        X = f"/tmp/vc/slices/{a.key}_{name}"; os.makedirs(X, exist_ok=True)
        for s in range(-a.reach - 4, a.reach + 11, 2): g = np.asarray(v[L // 2 - s]).astype(np.float32); lo, hi = np.percentile(g[g > 0], [.5, 99.7]); cv2.imwrite(f"{X}/{s:+03d}.jpg", ((g - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    os.environ.update(OMP_NUM_THREADS="1", OMP_WAIT_POLICY="passive"); Gd = guard(cfg, f"{W}/mesh", W, D); print('guard', round(time.time() - t0), 's', flush=True); todo = [(vol, s, f"{a.out}/depth_{s:+03d}.png", a.overlap, Gd[s][2]) for s in sorted(D, key=abs)]; todo = [j for j in todo if not os.path.exists(j[2])]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        for s, t in ex.map(read, todo): print(f"depth {s:+d}: {t} s", flush=True)
    S = 760; n = 3; T = []; Fb, faces = fibres(v, D, f"{a.out}/fibre.npz"); print("written faces (fibres across) near depth", faces, flush=True)
    for s in D:
        g = cv2.imread(f"{a.out}/depth_{s:+03d}.png", 0); m = cv2.resize(Gd[s][2].astype(np.uint8), g.shape[::-1], interpolation=cv2.INTER_NEAREST); g = np.where(m > 0, g, 60 + g // 4).astype(np.uint8); g = cv2.resize(g, (S, round(S * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA); g = cv2.copyMakeBorder(g, 26, 0, 0, 6, cv2.BORDER_CONSTANT, value=70)
        cv2.putText(g, f"{name[:4]} {s:+d}   on a sheet {Gd[s][0]:.2f}, parallel {Gd[s][1]:.2f}, fibres {Fb[min(Fb, key=lambda q: abs(q - s))]:+.2f}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .6, 255, 1); cm = 1e4 / cfg["um_per_px"] * S / v.shape[2]; cv2.line(g, (S - 10 - int(cm), g.shape[0] - 8), (S - 10, g.shape[0] - 8), 255, 3); T.append(g)
    T += [T[0] * 0] * (-len(T) % n); cv2.imwrite(f"{a.out}/sheet.jpg", np.vstack([np.hstack(T[i:i + n]) for i in range(0, len(T), n)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(dict(engine="openvino bf16", patch=P, key=a.key, side=sd, levelled=lev, depths=D, guard={s: Gd[s][:2] for s in D}, fibre=Fb, written_faces=faces, overlap=a.overlap, reader="argus-v3", bar="1 cm", seconds=round(time.time() - t0)), open(f"{a.out}/scan.json", "w"), indent=1)
    if not os.environ.get("KEEP_STACK"): os.remove(vol)
    print("done", a.out, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__": main()
