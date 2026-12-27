"""Re-score a sweep patch with text lines put level, and write upright previews.

Grown meshes sit at arbitrary angles, so in the rendered image the text lines (which run around the
scroll at constant height z) can be tilted. This reads the mesh's z.tif, then for each ink map:
- line-rhythm spectra with every window turned to the local line direction (rhythm_up_<map>.npz),
- upright_<map>.jpg: the whole map turned so the scroll top is up (half size, contrast-stretched).
Summary goes to <patch>/rhythm_up.json. Usage: python -I upright.py PATCH_DIR [PATCH_DIR ...]
"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rhythm as R
from scipy import ndimage
from PIL import Image
import tifffile
Image.MAX_IMAGE_PIXELS = None
OFFSETS = tuple(range(-20, 21, 5))
# One tilt per patch (circular mean of the mesh's height direction) plus a +-20 degree search. Turning every
# window to its own local height direction scored real text lower on PHerc0841 (trust-test thread, 22 Dec):
# text lines don't follow constant z closely enough. Calibrate thresholds with the same search on blanks.


def score(spec_mean, f_mm):
    s, f = R.band_snr(spec_mean, f_mm)
    wide = np.where((f_mm >= 1 / 10) & (f_mm <= 1 / 2.5))[0]; k = wide[np.argmax(spec_mean[wide])]
    return dict(pooled=round(float(s), 2), pitch_mm=round(1 / float(f), 2), wide_peak_mm=round(1 / float(f_mm[k]), 2),
                peak_interior=bool(1 / 6.5 < f_mm[k] < 1 / 3.0 and k not in (wide[0], wide[-1])))


def run(pdir, win_mm=14.4):
    meta = json.load(open(f"{pdir}/meta.json")); um = meta["config"]["um_per_px"]
    zg = tifffile.imread(f"{pdir}/mesh/z.tif")
    out = {}
    for p in sorted(glob.glob(f"{pdir}/ink_*.png")):
        name = os.path.basename(p)[4:-4]
        img = np.asarray(Image.open(p)).astype(np.float32)
        if img.ndim == 3: img = img[..., 0]
        valid = ndimage.binary_erosion(img > 0, iterations=32)
        if valid.mean() < 0.05: out[name] = {"n": 0}; continue
        phi_f = R.z_angle_field(zg, img.shape[0] / zg.shape[0], img.shape)
        mean_dir = float(np.angle(np.exp(1j * phi_f[valid]).mean()))
        phi = np.full(img.shape, mean_dir, np.float32)
        F = R.highpass(img, valid, int(round(2340 / um)))
        win = int(round(win_mm * 1000 / um)); f_mm = R.freqs_per_mm(um)
        # Lines may sit a few degrees off the scroll's height axis, and a 10 degree error already
        # smears the rhythm, so try small offsets. The along-line control gets the same search.
        best = None; by_off = {}; orth = []
        for off in OFFSETS:
            S, O = R.oriented_window_spectra(F, valid, phi + np.radians(off), win, win // 4)
            So, _ = R.oriented_window_spectra(F, valid, phi + np.radians(off), win, win // 4, orth=True)
            if not len(S): continue
            sc = score(S.mean(0), f_mm); by_off[off] = sc["pooled"]; orth.append(score(So.mean(0), f_mm)["pooled"] if len(So) else 0)
            if best is None or sc["pooled"] > best[0]["pooled"]: best = (sc, off, S, So, O)
        r = {"n": 0}
        if best:
            sc, off, S, So, O = best
            np.savez_compressed(f"{pdir}/rhythm_up_{name}.npz", S=S.astype(np.float32), So=So.astype(np.float32), origins=O, um=um, win=win, offset=off)
            r = {"n": len(S), **sc, "offset_deg": off, "by_offset": by_off, "pooled_orth_best": round(float(max(orth)), 2),
                 "near_fibre_bump": bool(4.3 <= sc["pitch_mm"] <= 4.8)}   # blank recto papyrus gives a broad bump at 4.4-4.7 mm
        pv = phi_f[valid]
        r["tilt_deg"] = round(float(np.degrees(mean_dir)), 1)
        r["tilt_spread_deg"] = round(float(np.degrees(np.sqrt(-2 * np.log(abs(np.exp(1j * pv).mean()) + 1e-9)))), 1)
        out[name] = r
        # upright preview: turn so z increases upwards (rows decrease with z)
        rot = 90 + np.degrees(mean_dir)
        lo, hi = np.percentile(img[valid], [1, 99.7])
        u8 = ((img - lo) / (hi - lo + 1e-6)).clip(0, 1)
        up = ndimage.rotate(u8[::2, ::2], rot, reshape=True, order=1, cval=0)
        Image.fromarray((up * 255).astype(np.uint8)).save(f"{pdir}/upright_{name}.jpg", quality=85)
    json.dump(out, open(f"{pdir}/rhythm_up.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(d, json.dumps(run(d.rstrip("/"))), flush=True)
