"""How large is the piece of the sheet that holds the counted marks? Measured on the flattened mesh page_z13600 from the
outline boxes in marks.json: width and height in mm, and the smallest turned rectangle.   python extent.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from common import *
from draw import place_mask
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); p, n, m = surface(os.path.join(here, "meshes", "page_z13600")); K = {k["id"]: k for k in json.load(open(os.path.join(here, "marks.json")))["marks"]}; N = json.load(open(os.path.join(here, "tables", "numbers.json")))
for name in ("count_rebuilt", "count_published"):
    for part in ("counted", "clear"):
        r, c = np.nonzero(np.any([place_mask(p, K[i]["place"], m) for i in N[name][part]], 0)); f = UM / 1000; a, b = (r.max() - r.min()) * f, (c.max() - c.min()) * f
        (_, (w, h), _) = cv2.minAreaRect(np.ascontiguousarray(np.stack([c, r], 1)[::7] * f, dtype="f4")); print(f"{name}, {part}, {len(N[name][part])} marks: {b:.1f} mm wide, {a:.1f} mm high, {a * b / 100:.1f} cm2; turned rectangle {min(w, h):.1f} x {max(w, h):.1f} mm, {w * h / 100:.1f} cm2")
