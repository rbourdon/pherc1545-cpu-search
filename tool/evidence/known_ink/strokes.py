"""Parts of strokes that only one picture draws, and how many of them are real.   python strokes.py READER [CUT [PICTURE.jpg]] > strokes_READER.txt

A part is a connected region above CUT (default 0.5) in one picture and at or below it in the other, after wiping away rims thinner
than 0.1 mm, of at least 0.1 mm2. REAL: at least half of it lies on known ink. INVENTED: less than a quarter does. The chance is how
often the same shape is REAL when it is dropped at random on papyrus that the two pictures don't both call ink (2000 places)."""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as nd

HERE, READER = os.path.dirname(os.path.abspath(__file__)), sys.argv[1]
CUT, MM2, rng = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5, 0.009366**2, np.random.default_rng(0)
GREEN, YELLOW, RED = (90, 220, 90), (60, 220, 255), (70, 70, 255)
disc, count, panels = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), {}, []
for piece in "krl":
    m = np.load(f"{HERE}/maps/{piece}.npz")
    old, new = (m[f"{v}_{READER}"].astype("f4") / 255 for v in ("published", "rebuilt"))
    known, (h, w) = m["known"] > 127, old.shape
    seen = cv2.erode(nd.binary_closing((old > 0) & (new > 0), iterations=3).astype("u1"), np.ones((15, 15))) > 0
    free = seen & ~((old > CUT) & (new > CUT))
    panel = cv2.cvtColor((new * 150).astype("u1"), cv2.COLOR_GRAY2BGR)
    for name, own, other in (("rebuilt", new, old), ("published", old, new)):
        part, _ = nd.label(cv2.morphologyEx(((own > CUT) & (other <= CUT) & seen).astype("u1"), cv2.MORPH_OPEN, disc))
        for i, box in enumerate(nd.find_objects(part), 1):
            shape = part[box] == i
            if shape.sum() * MM2 < 0.1:
                continue
            on = known[box][shape].mean()
            y, x = np.nonzero(shape)
            tries = []
            for _ in range(20000):
                y0, x0 = rng.integers(h - shape.shape[0] + 1), rng.integers(w - shape.shape[1] + 1)
                if free[y0 + y[::7], x0 + x[::7]].mean() > 0.9:
                    tries.append(known[y0 + y[::3], x0 + x[::3]].mean() >= 0.5)
                if len(tries) >= 2000:
                    break
            verdict = "REAL" if on >= 0.5 else "INVENTED" if on < 0.25 else "UNCLEAR"
            chance = np.mean(tries) if len(tries) > 50 else np.nan
            print(f"piece {piece}, only on the {name} layers: {shape.sum() * MM2:.2f} mm2 at column {box[1].start + x.mean():.0f} row {box[0].start + y.mean():.0f}, "
                  f"{on:.2f} of it on known ink: {verdict} (chance {chance:.2f}; it reads {own[box][shape].mean():.2f} here and {other[box][shape].mean():.2f} on the other layers)")
            if name == "rebuilt":
                edge, _ = cv2.findContours((part == i).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(panel, edge, -1, {"REAL": GREEN, "UNCLEAR": YELLOW, "INVENTED": RED}[verdict], 4, cv2.LINE_AA)
            count.setdefault(name, []).append((verdict, chance))
    edge, _ = cv2.findContours(known.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    panels.append(cv2.copyMakeBorder(cv2.drawContours(panel, edge, -1, (60, 180, 255), 1, cv2.LINE_AA), 0, 0, 24, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22)))
for name, v in count.items():
    print(f"ONLY ON THE {name.upper()} LAYERS: {len(v)} parts, " + ", ".join(f"{sum(q == k for q, _ in v)} {k.lower()}" for k in ("REAL", "UNCLEAR", "INVENTED")) + f"; by chance about {np.nansum([c for _, c in v]):.1f} would be real")
if len(sys.argv) > 3:
    page = cv2.copyMakeBorder(np.hstack(panels), 24, 170, 0, 24, cv2.BORDER_CONSTANT, value=(22, 22, 22))
    text = lambda s, y, x=24: cv2.putText(page, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (225, 225, 225), 2, cv2.LINE_AA)
    y, cm = page.shape[0] - 150, round(10000 / 9.366)
    cv2.rectangle(page, (24, y), (24 + cm, y + 10), (245, 245, 245), -1)
    text("1 cm", y + 18, 38 + cm)
    text(f"PHerc0841, pieces k, r and l: ink read by {READER} on the rebuilt layers. Thin orange line: known ink (the organisers' ink map of the 2.4 um scan).", y + 66)
    text(f"Parts of strokes above {CUT:g} that the published layers don't show: green real, yellow unclear, red invented. Scans: Vesuvius Challenge, CC BY-NC 4.0.", y + 106)
    cv2.imwrite(sys.argv[3], page, [cv2.IMWRITE_JPEG_QUALITY, 90])
