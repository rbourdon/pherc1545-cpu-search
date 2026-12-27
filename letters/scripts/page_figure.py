"""The figure of the whole page and the numbers per mark, used by redraw_published.py, redraw_rebuilt.py and make_figures.py."""
import csv, numpy as np
from draw import *
from common import UM


def page_figure(out, p, m, panels, marks, width=1150, columns=2, title=None, names=None, footer=None):
    """panels: (title, picture, kind, scan[, mask]). Kind = "layer" (drawn grey) or "ink"; scan = "published" or "rebuilt", whose verdicts colour the outlines."""
    marks = dict(marks, marks=[k for k in marks["marks"] if k.get("surface", "page_z13600") == "page_z13600" or k["id"] == "1.D"])      # 1.A to 1.C lie left of this surface
    H, W = m.shape; h = round(H * width / W); s = width / W; mm = s * 1000 / UM; L, T, G = 96, 100, 30; top = 70 if title else 10; rows = -(-len(panels) // columns)
    im = Image.new("RGB", (columns * (width + L + G) + 20, top + rows * (h + T + 40) + 175), PAPER); d = ImageDraw.Draw(im)
    if title: d.text((L, 16), title, font=font(36, True), fill=INK)
    zc = np.where(m, p[..., 2], np.nan); xc = np.where(m, p[..., 0], np.nan)
    with np.errstate(all="ignore"): zr, xr = np.nanmedian(zc, 1), np.nanmedian(xc, 0)
    for i, (t, a, kind, st, *own) in enumerate(panels):
        mo = own[0] if own else m                                                   # the pixels this scan really covers
        x0, y0 = L + (i % columns) * (width + L + G), top + T + (i // columns) * (h + T + 40)
        g = fit(grey(a, mo) if kind == "layer" else ink(a, mo), width)
        for k in marks["marks"]:
            q = place_mask(p, k["place"], m)
            if q.any(): on = k[st] == "counted"; outline(g, q, GREEN if on else ORANGE, 4 if on else 2, dash=not on)
        im.paste(g, (x0, y0)); d.text((x0, y0 - 62), t, font=font(27, True), fill=INK, anchor="lm")
        for k in marks["marks"]:
            q = place_mask(p, k["place"], m)
            if not q.any() or kind == "layer": continue
            r, c = np.nonzero(q); txt = k["id"] + (("  " + names[st][k["id"]]) if names and k["id"] in names.get(st, {}) else ""); on = k[st] == "counted"
            d.text((x0 + (c.min() + 6) * s, y0 + r.min() * s - 4), txt, font=font(25 if on else 20, on), fill=GREEN if on else ORANGE, anchor="ls", stroke_width=3, stroke_fill=PAPER)
        for n in sorted({k["id"][0] for k in marks["marks"]}):                       # the rows, named at the right edge
            zz = [(k["place"][2] + k["place"][3]) / 2 for k in marks["marks"] if k["id"][0] == n]; d.text((x0 + width - 8, y0 + np.nanargmin(np.abs(zr - np.mean(zz))) * s), f"row {n}", font=font(24, True), fill=GREY, anchor="rm", stroke_width=4, stroke_fill=PAPER)
        for z in range(int(np.ceil(np.nanmin(zr) / 500) * 500), int(np.nanmax(zr)) + 1, 500):
            r = np.nanargmin(np.abs(zr - z)) * s; d.line((x0 - 10, y0 + r, x0 - 1, y0 + r), fill=INK, width=2); d.text((x0 - 14, y0 + r), str(z), font=font(19), fill=GREY, anchor="rm")
        for x in range(int(np.ceil(np.nanmin(xr) / 500) * 500), int(np.nanmax(xr)) + 1, 500):
            c = np.nanargmin(np.abs(xr - x)) * s; d.line((x0 + c, y0 - 9, x0 + c, y0 - 1), fill=INK, width=2); d.text((x0 + c, y0 - 12), str(x), font=font(17), fill=GREY, anchor="mb")
    y = im.size[1] - 150; bar(d, (L, y), 10, mm, "1 cm"); d.text((L, y + 34), "Scales: x along the top and z at the left, in voxels of the published scan (9.362 um). Pale blue: no papyrus on this surface.", font=font(20), fill=GREY)
    d.text((L, y + 64), "Green, solid: counted in this column. Orange, dashed: put to blind readers and not counted. Black in an ink map is what a computer program takes for ink, not a photograph.", font=font(20), fill=GREY)
    if footer: d.text((L, y + 94), footer, font=font(20), fill=GREY)
    im.save(out); return im


def mark_numbers(p, m, maps, marks, out):
    """per mark: mm2 of ink over 0.5 from the front, and the share of that area where the reader also draws ink from behind"""
    names = sorted({r for r, _ in maps}); f = csv.writer(open(out, "w", newline="")); f.writerow(["mark", "status_published", "status_rebuilt"] + [f"{r}_{k}" for r in names for k in ("front_mm2", "back_percent")])
    for k in marks["marks"]:
        q = place_mask(p, k["place"], m)
        if q.sum() < 2000: continue
        row = [k["id"], k["published"], k["rebuilt"]]
        for r in names:
            a = q & (maps[r, "front"] > .5); row += [f"{a.sum() * UM ** 2 / 1e6:.2f}", f"{100 * (a & (maps[r, 'back'] > .5)).sum() / max(a.sum(), 1):.0f}" if a.sum() > 1000 else ""]
        f.writerow(row); print("  ", *row)
