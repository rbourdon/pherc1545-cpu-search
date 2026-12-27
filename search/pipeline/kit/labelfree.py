"""Label-free line-rhythm score for ink maps (no truth used).

Usage: python -I labelfree.py WIN_MM UM_PER_PX map1 [map2 ...]   (PNG or TIF, white = ink)
For each map: square windows of WIN_MM, step WIN_MM/4. Per window, the score is the peak power in the
3-6.5 mm line band of the across-line profile, over the median of the flanking frequencies.
Also reports the pooled (mean) spectrum score and pitch, and two controls on the same windows:
shuffled profile order and the orthogonal (along-line) profile. Prints one JSON line per map.
"""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rhythm as R
from scipy import ndimage
from PIL import Image
Image.MAX_IMAGE_PIXELS = None


def load(p):
    if p.endswith((".tif", ".tiff")):
        import tifffile
        return tifffile.imread(p)
    return np.asarray(Image.open(p))


def score_map(a, um, win_mm, rng):
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., 0]
    win = int(round(win_mm * 1000 / um)); step = max(win // 4, 1)
    valid = ndimage.binary_erosion(a > 0, iterations=32)
    f_mm = R.freqs_per_mm(um)
    F = R.highpass(a, valid, int(round(2340 / um)))     # 2.3 mm background
    S, O, _ = R.window_spectra(F, valid, win, step, min_valid=0.85)
    if len(S) == 0:
        return dict(n=0)
    Ss, _, _ = R.window_spectra(F, valid, win, step, shuffle=True, rng=rng, min_valid=0.85)
    So, _, _ = R.window_spectra(F, valid, win, step, axis=1, min_valid=0.85)
    w, _ = R.band_snr(S, f_mm); wo, _ = R.band_snr(So, f_mm)
    s, f = R.band_snr(S.mean(0), f_mm)
    return dict(n=len(S), win_median=round(float(np.median(w)), 2), win_orth_median=round(float(np.median(wo)), 2),
                pooled=round(float(s), 2), pitch_mm=round(1 / float(f), 2),
                pooled_shuffled=round(float(R.band_snr(Ss.mean(0), f_mm)[0]), 2), pooled_orth=round(float(R.band_snr(So.mean(0), f_mm)[0]), 2),
                win_scores=[round(float(x), 2) for x in w])


if __name__ == "__main__":
    win_mm, um = float(sys.argv[1]), float(sys.argv[2])
    rng = np.random.default_rng(0)
    for p in sys.argv[3:]:
        r = score_map(load(p), um, win_mm, rng)
        r["map"] = p
        print(json.dumps(r), flush=True)
