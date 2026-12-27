"""The picture of one piece: one layer and the ink maps for each version, with the known ink outlined.

    python figure.py k piece_k.jpg              the three readers added up
    python figure.py k piece_k_readers.jpg all  each reader by itself"""
import os
import sys

import cv2
import numpy as np

HERE, READERS = os.path.dirname(os.path.abspath(__file__)), ("argus-v3", "reader-v4", "reader-v5")
COLUMNS = (("published", "Published volume"), ("rebuilt", "Rebuilt from the raw frames"), ("sharper", "2.4 um scan, sampled at 9.4 um"))
FONT, WHITE, CM = cv2.FONT_HERSHEY_SIMPLEX, (245, 245, 245), round(10000 / 9.366)
piece, out = sys.argv[1:3]
each = sys.argv[3:] == ["all"]
m = np.load(f"{HERE}/maps/{piece}.npz")
h, w = m["known"].shape


def odds(q):
    q = np.clip(q / 255.0, 0.002, 0.998)
    return np.log(q / (1 - q))


def grey(a):
    lo, hi = np.percentile(a[a > 0], [0.5, 99.5])
    return np.clip((a.astype("f4") - lo) / (hi - lo) * 255, 0, 255).astype("u1")


def known_edges(image):
    colour = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    outline, _ = cv2.findContours((cv2.GaussianBlur(m["known"], (0, 0), 4) > 127).astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(colour, outline, -1, (60, 180, 255), 2, cv2.LINE_AA)


def ink(version, readers):
    return known_edges(np.round(255 / (1 + np.exp(-sum(odds(m[f"{version}_{r}"]) for r in readers) / len(readers)))).astype("u1"))


gap, head = 24, 64
rows = [[ink(v, [r]) for v, _ in COLUMNS] for r in READERS] if each else [[cv2.cvtColor(grey(m[f"layer_{v}"]), cv2.COLOR_GRAY2BGR) for v, _ in COLUMNS], [ink(v, READERS) for v, _ in COLUMNS]]
page = np.full((head + len(rows) * (h + gap) + 150, 3 * w + 4 * gap, 3), 22, np.uint8)
for j, (_, title) in enumerate(COLUMNS):
    x = gap + j * (w + gap)
    cv2.putText(page, title, (x, 44), FONT, 1.1, WHITE, 2, cv2.LINE_AA)
    for i in range(len(rows)):
        y = head + i * (h + gap)
        page[y : y + h, x : x + w] = rows[i][j]
y = head + len(rows) * (h + gap) + 14
if w >= CM:
    raise SystemExit("piece wider than expected")
cv2.rectangle(page, (gap, y), (gap + CM, y + 10), WHITE, -1)
cv2.putText(page, "1 cm", (gap + CM + 14, y + 16), FONT, 0.9, WHITE, 2, cv2.LINE_AA)
what = "ink maps by argus-v3 (top), reader-v4 (middle) and reader-v5 (bottom); white is ink." if each else "layer on the surface (top) and ink maps (bottom). White: ink as read by argus-v3, reader-v4 and reader-v5 together (mean log odds)."
notes = (f"PHerc0841, sheet 20260220214732, piece {piece}: {what}",
         "Orange outline: known ink, from the organisers' ink map of the 2.4 um scan (volume 20260319124803). Published volume: 20250821151531. Scans: Vesuvius Challenge, CC BY-NC 4.0.")
for i, text in enumerate(notes):
    cv2.putText(page, text, (gap, y + 62 + 40 * i), FONT, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
cv2.imwrite(out, page, [cv2.IMWRITE_JPEG_QUALITY, 90])
