"""How much ink do the readers draw on the page outside every box that was put to blind readers? From maps/ alone.
Ink = map over 0.5 on the front. Prints mm2 on the whole page, inside the counted boxes, only in boxes that did not count, outside all.
  python ink_outside.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from common import *
from draw import place_mask
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); p, n, m = surface(os.path.join(here, "meshes", "page_z13600")); K = json.load(open(os.path.join(here, "marks.json")))["marks"]; N = json.load(open(os.path.join(here, "tables", "numbers.json")))
B = {k["id"]: place_mask(p, k["place"], m) for k in K}; every = np.any(list(B.values()), 0); mm = (UM / 1000) ** 2
for s in ("published", "rebuilt"):
    c = np.any([B[i] for i in N["count_" + s]["counted"]], 0)
    for r in ("argus-v3", "reader-v4"):
        v = cv2.imread(os.path.join(here, "maps", f"page_z13600_{s}_{r}_front.png"), 0)
        if v.shape != m.shape: v = cv2.resize(v, m.shape[::-1], interpolation=cv2.INTER_LINEAR)
        i = m & (v > 127); t = i.sum() * mm; print(f"{s}, {r}: {t:.1f} mm2 of ink, {(i & c).sum() * mm:.1f} in the counted boxes, {(i & every & ~c).sum() * mm:.1f} only in boxes that did not count, {(i & ~every).sum() * mm:.1f} outside every box; papyrus {m.sum() * mm:.0f} mm2")
