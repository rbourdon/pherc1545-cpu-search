"""Drawing helpers: grey layers, ink maps, outlines of marks, a scale bar, labels."""
import os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from common import UM
INK, PAPER, GREEN, ORANGE, GREY = (25, 25, 28), (255, 255, 255), (0, 135, 95), (205, 95, 0), (95, 95, 100)


def font(size, bold=False):
    for f in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial Bold.ttf" if bold else "Arial.ttf"):
        for d in ("", "/usr/share/fonts/truetype/dejavu/"):
            try: return ImageFont.truetype(d + f, size)
            except OSError: pass
    return ImageFont.load_default(size)


def grey(x, m, lo=1, hi=99.5):
    """a layer as it is: bright = dense, black = no papyrus or not covered"""
    a, b = np.percentile(x[m], (lo, hi)); return np.uint8(np.clip((x.astype("f4") - a) / max(b - a, 1e-6), 0, 1) * 235 * m + 10 * m)


def ink(p, m):
    """chance of ink from 0 (white) to 1 (black); pixels the surface doesn't cover are pale blue"""
    g = np.uint8(255 - np.clip(p, 0, 1) * 235); rgb = np.repeat(g[..., None], 3, -1); rgb[~m] = (222, 230, 240); return rgb


def fit(a, w):
    a = np.repeat(a[..., None], 3, -1) if a.ndim == 2 else a; s = w / a.shape[1]
    return Image.fromarray(cv2.resize(a, (w, max(1, round(a.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC))


def place_mask(p, place, m=None):
    x0, x1, z0, z1 = place; k = (p[..., 0] >= x0) & (p[..., 0] <= x1) & (p[..., 2] >= z0) & (p[..., 2] <= z1); return k if m is None else k & m


def bar(d, xy, mm, px_per_mm, text, colour=INK, size=26):
    x, y = xy; d.rectangle((x, y, x + mm * px_per_mm, y + 9), fill=colour); d.text((x + mm * px_per_mm + 14, y + 4), text, font=font(size), fill=colour, anchor="lm")


def outline(im, mask, colour, width=3, dash=False):
    """draw the edge of a full-size mask on a picture that was resized to im.size"""
    k = cv2.resize(np.uint8(mask), im.size, interpolation=cv2.INTER_NEAREST); d = ImageDraw.Draw(im)
    for c in cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0]
        if len(c) < 20: continue
        if not dash: d.line([tuple(map(int, q)) for q in c] + [tuple(map(int, c[0]))], fill=colour, width=width)
        else:
            for i in range(0, len(c), 22): d.line([tuple(map(int, q)) for q in c[i:i + 13]], fill=colour, width=width)
