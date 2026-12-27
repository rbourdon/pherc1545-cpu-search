"""PHerc0139, published against rebuilt volume: the readers' scores on known ink, and the picture.

    python score.py collect w047 WORK      once: puts the ink maps and one layer of each volume into maps_w047.npz
    python score.py > score.txt       the table (as in ../known_ink/score.py) and sheet.jpg"""
import os
import sys

import cv2
import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
READERS, VERSIONS = ("argus-v3", "reader-v4", "reader-v5"), (("published", "Published volume"), ("rebuilt", "Organisers' rebuilt volume"))
if sys.argv[1:2] == ["collect"]:
    sheet, work = sys.argv[2:4]
    maps = {f"{v}_{r}": np.round(np.load(f"{work}/{v}_{r}.npy").astype("f4") * 255).astype("u1") for v, _ in VERSIONS for r in READERS}
    layers = {f"layer_{v}": tifffile.imread(f"{work}/{v}/10.tif") for v, _ in VERSIONS}
    if sheet != "w047":  # no picture of this one: keep only where the layers have a value
        layers = {k: (v > 0).astype("u1") for k, v in layers.items()}
    np.savez_compressed(f"{HERE}/maps_{sheet}.npz", known=np.load(f"{work}/known_ink.npy"), **maps, **layers)
    sys.exit()


def precision(ink, value):
    ink = ink[np.argsort(-value, kind="stable")].astype("f8")
    right = np.cumsum(ink)
    share = right / np.arange(1, len(ink) + 1)
    return (share * ink).sum() / ink.sum(), (right[share >= 0.8][-1] if (share[2000:] >= 0.8).any() else 0) / ink.sum()


def odds(q):
    q = np.clip(q / 255.0, 0.002, 0.998)
    return np.log(q / (1 - q))


SHEETS = {"w047": "sheet w047 (20260206000001), on no training list we know of", "w040": "sheet w040 (20250831000000), which argus-v3 and reader-v4 were trained on"}
print("average precision / known ink found at 80 % right")
for sheet, title in reversed(SHEETS.items()):  # w047 last, for the picture
    m = np.load(f"{HERE}/maps_{sheet}.npz")
    inside = np.zeros(m["known"].shape, bool)
    inside[16:-16, 16:-16] = True
    mean = np.mean([m[f"{v}_{r}"].astype("f4") for v, _ in VERSIONS for r in READERS], 0)
    soft = cv2.GaussianBlur(m["known"].astype("f4") / 255, (0, 0), 4)
    fit = lambda dy, dx: np.corrcoef(mean[inside][::23], np.roll(soft, (dy, dx), (0, 1))[inside][::23])[0, 1]
    shift = max((fit(dy, dx), dy, dx) for dy in range(-14, 15, 2) for dx in range(-14, 15, 2))[1:]  # one shift for everything
    known = np.roll(soft, shift, (0, 1))
    ink = known > 0.5
    use = inside & (ink | (known < 0.2)) & (m["layer_published"] > 0) & (m["layer_rebuilt"] > 0)
    print(f"\nPHerc0139, {title}: {use.shape[0]} x {use.shape[1]} pixels, share of ink {ink[use].mean():.2f}, known ink moved by {shift}")
    print(f"{'':28s}" + "".join(f"{r:>16s}" for r in (*READERS, "all three")))
    for version, name in VERSIONS:
        maps = {r: odds(m[f"{version}_{r}"]) for r in READERS}
        maps["all three"] = sum(maps.values())
        print(f"{name:28s}" + "".join("     %.3f / %.2f" % precision(ink[use][::7], q[use][::7]) for q in maps.values()))

outline, _ = cv2.findContours(ink.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
panels = []
for v, _ in VERSIONS:
    a = m[f"layer_{v}"].astype("f4")
    lo, hi = np.percentile(a[a > 0], [0.5, 99.5])
    p = np.round(255 / (1 + np.exp(-sum(odds(m[f"{v}_{r}"]) for r in READERS) / 3))).astype("u1")
    panels.append([cv2.cvtColor(np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype("u1"), cv2.COLOR_GRAY2BGR),
                   cv2.drawContours(cv2.cvtColor(p, cv2.COLOR_GRAY2BGR), outline, -1, (60, 180, 255), 2, cv2.LINE_AA)])
h, w = ink.shape
page = np.full((64 + 2 * (h + 24) + 150, 2 * w + 72, 3), 22, np.uint8)
write = lambda s, x, y, size: cv2.putText(page, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (235, 235, 235), 2, cv2.LINE_AA)
for j, (_, title) in enumerate(VERSIONS):
    write(title, 24 + j * (w + 24), 44, 1.1)
    for i in range(2):
        page[64 + i * (h + 24) : 64 + i * (h + 24) + h, 24 + j * (w + 24) : 24 + j * (w + 24) + w] = panels[j][i]
y, cm = 64 + 2 * (h + 24) + 14, round(10000 / 9.362)
cv2.rectangle(page, (24, y), (24 + cm, y + 10), (245, 245, 245), -1)
write("1 cm", 38 + cm, y + 16, 0.9)
write("PHerc0139, sheet 20260206000001 (w047): layer on the surface (top) and ink maps (bottom). White: ink as read by argus-v3, reader-v4 and reader-v5 together (mean log odds).", 24, y + 62, 0.9)
write("Orange outline: known ink, from the organisers' ink map of the 2.4 um scan 20260102150214. Volumes: 20250728140407 and 20261223220525. Scans: Vesuvius Challenge, CC BY-NC 4.0.", 24, y + 102, 0.9)
cv2.imwrite(f"{HERE}/sheet.jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 90])
