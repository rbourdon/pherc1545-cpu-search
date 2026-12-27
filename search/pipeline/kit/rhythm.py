"""Rhythm statistics: look for the regular spacing of text lines in a flattened scroll image.

Writing in a column has a steady line pitch (about 4-5 mm in the scrolls read so far). Any feature
that is even slightly correlated with ink then carries a periodic component across the lines. One
window is too noisy to show it, but power spectra of many windows add up, so a weak signal can
emerge from the average. No ink labels are needed.

Conventions: images are (rows, cols); text lines run along cols (horizontal), stacked down rows.
All lengths in pixels unless a name ends in _mm.
"""
import numpy as np
from scipy import ndimage

NFFT = 4096


def highpass(img, valid, sigma, ds=16):
    """Subtract a normalised Gaussian background, computed over valid pixels only.
    The background is computed on a grid downsampled by ds (sigma >> ds), then upsampled."""
    f = np.where(valid, img.astype(np.float32), 0)
    H, W = f.shape
    hh, ww = -(-H // ds), -(-W // ds)
    pad = lambda a: np.pad(a, ((0, hh * ds - H), (0, ww * ds - W)))
    fs = pad(f).reshape(hh, ds, ww, ds).mean((1, 3))
    vs = pad(valid.astype(np.float32)).reshape(hh, ds, ww, ds).mean((1, 3))
    bs = ndimage.gaussian_filter(fs, sigma / ds) / np.maximum(ndimage.gaussian_filter(vs, sigma / ds), 1e-3)
    b = ndimage.zoom(bs, ds, order=1)[:H, :W]
    out = np.where(valid, f - b, 0)
    s = out[valid].std() if valid.any() else 1.0
    return out / max(s, 1e-6)


def window_spectra(F, valid, win, step, axis=0, min_valid=0.9, rng=None, shuffle=False):
    """Periodogram of the profile across lines for each window.

    axis=0: profile along rows (mean over columns), i.e. across horizontal text lines.
    axis=1: profile along columns, the orthogonal control.
    shuffle=True permutes the profile samples (destroys any spacing, keeps the values).
    Returns (spectra [n, NFFT//2+1], window origins [n, 2], phases [n, NFFT//2+1]).
    """
    H, W = F.shape
    wh, ww = (win, win) if np.isscalar(win) else win
    sh, sw = (step, step) if np.isscalar(step) else step
    taper = np.hanning(wh if axis == 0 else ww).astype(np.float32)
    specs, origins, phases = [], [], []
    for y in range(0, H - wh + 1, sh):
        for x in range(0, W - ww + 1, sw):
            v = valid[y:y + wh, x:x + ww]
            if v.mean() < min_valid:
                continue
            f = F[y:y + wh, x:x + ww]
            cnt = v.sum(axis=1 - axis)
            prof = f.sum(axis=1 - axis) / np.maximum(cnt, 1)
            prof = prof - prof.mean()
            if shuffle:
                prof = (rng or np.random.default_rng(0)).permutation(prof)
            c = np.fft.rfft(prof * taper, NFFT)
            p = np.abs(c) ** 2
            specs.append(p / max(p[1:].sum(), 1e-12)); phases.append(np.angle(c))
            origins.append((y, x))
    return np.array(specs), np.array(origins), np.array(phases)


def freqs_per_mm(um_per_px):
    return np.fft.rfftfreq(NFFT, d=um_per_px / 1000.0)  # cycles per mm


def band_snr(spec, f_mm, band=(1 / 6.5, 1 / 3.0), flank=0.35):
    """Peak power in the line band over the median of the flanks (same width either side, in log f)."""
    inb = (f_mm >= band[0]) & (f_mm <= band[1])
    lo = (f_mm >= band[0] * (1 - flank)) & (f_mm < band[0])
    hi = (f_mm > band[1]) & (f_mm <= band[1] * (1 + flank))
    ref = np.median(spec[..., lo | hi], axis=-1)
    k = np.argmax(spec[..., inb], axis=-1)
    peak = spec[..., inb].max(axis=-1)
    return peak / np.maximum(ref, 1e-12), f_mm[inb][k]


def z_angle_field(z_grid, step, shape, smooth=3.0):
    """Direction (radians, in image (col, row) coords) in which scroll height z increases, per pixel.
    z_grid is the tifxyz z.tif (invalid <= 0) on a grid `step` pixels apart; shape is the image shape.
    Text lines run at constant z, so the across-line direction is this one."""
    z = z_grid.astype(np.float64); m = z > 0
    zf = np.where(m, z, 0)
    gr = np.zeros_like(z); gc = np.zeros_like(z)
    gr[1:-1] = (zf[2:] - zf[:-2]) / 2; gc[:, 1:-1] = (zf[:, 2:] - zf[:, :-2]) / 2
    ok = m.copy(); ok[1:-1] &= m[2:] & m[:-2]; ok[:, 1:-1] &= m[:, 2:] & m[:, :-2]
    ok[0] = ok[-1] = False; ok[:, 0] = ok[:, -1] = False
    w = ndimage.gaussian_filter(ok.astype(float), smooth)
    gr = ndimage.gaussian_filter(np.where(ok, gr, 0), smooth) / np.maximum(w, 1e-6)
    gc = ndimage.gaussian_filter(np.where(ok, gc, 0), smooth) / np.maximum(w, 1e-6)
    phi = np.arctan2(gr, gc)
    zoom = (shape[0] / z.shape[0], shape[1] / z.shape[1])
    c = ndimage.zoom(np.cos(phi), zoom, order=1)[:shape[0], :shape[1]]
    s = ndimage.zoom(np.sin(phi), zoom, order=1)[:shape[0], :shape[1]]
    return np.arctan2(s, c)


def oriented_window_spectra(F, valid, phi, win, step, min_valid=0.85, orth=False):
    """Like window_spectra(axis=0), but each window is resampled so its rows follow the local
    across-line direction (decreasing z downwards). orth=True takes the along-line profile instead."""
    H, W = F.shape; h = win // 2
    ii, jj = np.mgrid[-h:h, -h:h].astype(np.float32)
    taper = np.hanning(2 * h).astype(np.float32)
    Vf = valid.astype(np.float32)
    specs, origins = [], []
    for y in range(h, H - h + 1, step):
        for x in range(h, W - h + 1, step):
            if valid[y - h // 2:y + h // 2, x - h // 2:x + h // 2].mean() < min_valid:
                continue
            p = phi[y, x]; ac, ar = -np.cos(p), -np.sin(p)      # down the window = decreasing z
            bc, br = -ar, ac                                    # along the lines
            rows = y + ii * ar + jj * br; cols = x + ii * ac + jj * bc
            v = ndimage.map_coordinates(Vf, [rows, cols], order=0, cval=0)
            if v.mean() < min_valid:
                continue
            f = ndimage.map_coordinates(F, [rows, cols], order=1, cval=0)
            ax = 0 if orth else 1
            prof = (f * v).sum(axis=ax) / np.maximum(v.sum(axis=ax), 1)
            prof = prof - prof.mean()
            c = np.fft.rfft(prof * taper, NFFT); pw = np.abs(c) ** 2
            specs.append(pw / max(pw[1:].sum(), 1e-12)); origins.append((y, x))
    return np.array(specs), np.array(origins)
