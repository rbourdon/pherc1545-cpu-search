"""How much of the known ink do the readers find on each version of the layers?   python score.py > score.txt

Average precision: 1 is perfect, the share of ink on the piece is what a coin toss gets. "Found at 80 % right": lower the reader's
threshold until one marked pixel in five is wrong; this is the share of the known ink it has marked by then. "All three" adds the
three readers' log odds. The known ink is the organisers' ink map of the 2.4 um scan, so it is itself a reader's map and coarse."""
import os

import cv2
import numpy as np

HERE, READERS = os.path.dirname(os.path.abspath(__file__)), ("argus-v3", "reader-v4", "reader-v5")
VERSIONS = {"published": "published layers", "rebuilt": "rebuilt layers", "sharper": "2.4 um scan at our spacing", "rebuilt+sharper": "rebuilt and 2.4 um added"}


def precision(ink, value):
    ink = ink[np.argsort(-value, kind="stable")].astype("f8")
    right = np.cumsum(ink)
    share = right / np.arange(1, len(ink) + 1)
    return (share * ink).sum() / ink.sum(), (right[share >= 0.8][-1] if (share[2000:] >= 0.8).any() else 0) / ink.sum()


def odds(q):
    q = np.clip(q / 255.0, 0.002, 0.998)
    return np.log(q / (1 - q))


for piece, place in (("k", "middle"), ("r", "right"), ("l", "left")):
    m = np.load(f"{HERE}/maps/{piece}.npz")
    known = cv2.GaussianBlur(m["known"].astype("f4") / 255, (0, 0), 4)
    ink, inside = known > 0.5, np.zeros(known.shape, bool)
    inside[16:-16, 16:-16] = True
    use = inside & (ink | (known < 0.2))  # places where the known ink itself is unsure are left out
    print(f"\npiece {piece} ({place}), {known.size * 0.009366**2:.0f} mm2, share of ink {ink[use].mean():.2f}")
    print(f"{'':28s}" + "".join(f"{r:>16s}" for r in (*READERS, "all three")))
    for version, title in VERSIONS.items():
        maps = {r: sum(odds(m[f"{v}_{r}"]) for v in version.split("+")) for r in READERS}
        maps["all three"] = sum(maps.values())
        print(f"{title:28s}" + "".join("     %.3f / %.2f" % precision(ink[use][::7], q[use][::7]) for q in maps.values()))
