"""Render and ink-read meshes that already exist. Everything after growing is the same as in sweep.py, with the same
environment variables. Two uses:

  python -I sweep_meshes.py SCROLL_KEY --root MESH_ROOT [--ids a,b]
      Meshes from elsewhere, e.g. the organisers' raw auto-grown segments. MESH_ROOT/<id>/mesh is a tifxyz mesh in the
      listed scan's voxel frame, already cleaned with sheetgrow.apply_mask (untouched copy in mesh_full, its summary in
      sheet.json). Results: OUT/SCROLL_KEY/o_<id>/. A claim file lets several workers share one MESH_ROOT.
  python -I sweep_meshes.py SCROLL_KEY --finish s000,s006
      Sweep patches that were grown and masked before the machine stopped, so they need not be grown again.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time
import numpy as np
from PIL import Image
KIT = os.environ.get("KIT", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KIT)
import sweep as S, upright


def read_mesh(cfg, pdir, meta, legib):
    """Render pdir/mesh, run the ink models both ways, score and save previews. Writes meta.json when done."""
    key = cfg["key"]; pid = os.path.basename(pdir); ctdir = f"{S.WORK}/ct_{key}{S.TAG}"; vol_f = f"{S.WORK}/render_{key}{S.TAG}.npy"
    os.makedirs(ctdir, exist_ok=True)
    try:
        meta["inside_mask"] = round(S.mesh_inside_fraction(cfg, f"{pdir}/mesh"), 3)
        if meta["inside_mask"] < 0.8: raise RuntimeError(f"mesh mostly outside the scan mask ({meta['inside_mask']})")
        t = time.time(); env = dict(os.environ, LEVEL=str(cfg["render_level"]), CACHE=ctdir, LAYERS="25")
        subprocess.run([S.PY, "-I", f"{KIT}/render_seg.py", f"{pdir}/mesh", cfg["volume"], vol_f], env=env, check=True, capture_output=True)
        meta["render_s"] = round(time.time() - t, 1); S.log(pid, "rendered in", meta["render_s"], "s")
        vol = np.load(vol_f, mmap_mode="r"); Image.fromarray(np.asarray(vol[12])).save(f"{pdir}/ct_mid.jpg", quality=85)
        meta["inks"] = {}
        for name, ck in S.MODELS.items():
            r = subprocess.run([S.PY, "-I", f"{KIT}/inkrun.py", vol_f, ck, f"{pdir}/ink_{name}", "--direction", "both"], capture_output=True, text=True)
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            meta["inks"][name] = json.loads(line[-1]) if line else {"error": r.stderr[-500:]}
            for d in ("forward", "reverse"):
                f = f"{pdir}/ink_{name}_{d}.png"
                if not os.path.exists(f): continue
                im = np.array(Image.open(f))
                meta["inks"][name][d + "_legib"] = S.legibility(im, cfg["um_per_px"], legib)
                meta["inks"][name][d + "_rhythm"] = S.rhythm_score(im, cfg["um_per_px"], f"{pdir}/rhythm_{name}_{d}.npz")
                s = S.stretch(im); Image.fromarray(s).resize((s.shape[1] // 2, s.shape[0] // 2)).save(f"{pdir}/prev_{name}_{d}.jpg", quality=85)
        S.log(pid, "ink", {n: [v.get(d + "_legib", [{}])[0].get("score") for d in ("forward", "reverse")] for n, v in meta["inks"].items()})
    except Exception as e:
        meta["error"] = str(e)[-1500:]; S.log(pid, "ERROR", meta["error"][-300:])
    json.dump(meta, open(f"{pdir}/meta.json", "w"), indent=1)
    if meta.get("inks"):
        try: upright.run(pdir); S.log(pid, "upright done")
        except Exception as e: S.log(pid, "upright failed", str(e)[-300:])
    S.prune_dir(ctdir, S.CT_GB)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("--root"); ap.add_argument("--ids", default=""); ap.add_argument("--finish", default="")
    a = ap.parse_args(); cfg = json.load(open(f"{KIT}/scrolls.json"))[a.key]; cfg["key"] = a.key; out = f"{S.OUT}/{a.key}"; legib = S.load_legib()
    for s in [x for x in a.finish.split(",") if x]:
        for pdir in glob.glob(f"{out}/{s}_z*"):
            if os.path.exists(f"{pdir}/meta.json") or not os.path.exists(f"{pdir}/onsheet.png"): continue
            z, y, x = map(int, re.search(r"_z(\d+)_y(\d+)_x(\d+)$", pdir).groups())
            keep = np.asarray(Image.open(f"{pdir}/onsheet.png")) > 0; cell = (20 * cfg["um_per_px"] * 1e-4) ** 2
            read_mesh(cfg, pdir, {"scroll": a.key, "seed": {"x": x, "y": y, "z": z}, "config": cfg, "sheet": {"kept_cm2": round(float(keep.sum() * cell), 2)}}, legib)
    if not a.root: return
    info = {d: json.load(open(f"{a.root}/{d}/sheet.json")) for d in os.listdir(a.root) if os.path.exists(f"{a.root}/{d}/sheet.json")}
    for i in a.ids.split(",") if a.ids else sorted(info, key=lambda d: -info[d]["kept_cm2"]):
        pdir = f"{out}/o_{i.replace('auto_grown_', '')}"
        if os.path.exists(f"{pdir}/meta.json") or info[i]["kept_cm2"] < S.MIN_KEPT_CM2: continue
        try: os.close(os.open(f"{a.root}/{i}/claimed", os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        os.makedirs(pdir, exist_ok=True)
        for m in ("mesh", "mesh_full"): shutil.copytree(f"{a.root}/{i}/{m}", f"{pdir}/{m}", dirs_exist_ok=True)
        shutil.copy(f"{a.root}/{i}/onsheet.png", pdir)
        read_mesh(cfg, pdir, {"scroll": a.key, "source": f"organisers' segments/raw/{i}", "config": cfg, "sheet": info[i]}, legib)


if __name__ == "__main__":
    main()
