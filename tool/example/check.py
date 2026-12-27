"""Compare work/out with what the example should give, and draw work/example.jpg.   (--keep: store this run as the expected result)"""
import json
import os
import sys

import cv2
import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
out, expected = f"{HERE}/work/out", f"{HERE}/expected_layer_10.tif"
rebuilt, published = (tifffile.imread(f"{out}/{k}10.tif") for k in ("", "published/"))
if sys.argv[1:] == ["--keep"]:
    tifffile.imwrite(expected, rebuilt, compression="zlib")
want, s = tifffile.imread(expected), json.load(open(f"{out}/settings.json"))
if want.shape != rebuilt.shape:
    sys.exit(f"FAIL: the layers are {rebuilt.shape}, expected {want.shape}")
same = np.corrcoef(rebuilt.ravel(), want.ravel())[0, 1]
print(f"middle layer against the expected one: correlation {same:.4f} (over 0.999 is right)")
print(f"even against odd views {s['quality']['even_against_odd_views']:.3f}, with the published layers {s['quality']['correlation_with_published']:.3f}, {s['seconds']} s")

h, w = rebuilt.shape
page = np.full((h * 2 + 60 + 130, w * 4 + 72, 3), 22, np.uint8)
write = lambda t, x, y, size=0.8: cv2.putText(page, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (235, 235, 235), 2, cv2.LINE_AA)
for i, (a, title) in enumerate(((published, "Published volume"), (rebuilt, "Rebuilt from the raw frames"))):
    x = 24 + i * (2 * w + 24)
    lo, hi = np.percentile(a[a > 0], [0.5, 99.5])
    a = cv2.resize(np.clip((a.astype("f4") - lo) / (hi - lo) * 255, 0, 255).astype("u1"), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    page[56 : 56 + 2 * h, x : x + 2 * w] = a[..., None]
    write(title, x, 40, 1)
y, mm = 56 + 2 * h + 16, 10000 / s["voxel_um"] * 2
cv2.rectangle(page, (24, y), (24 + round(mm), y + 10), (245, 245, 245), -1)
write("1 cm", 38 + round(mm), y + 16)
write("PHerc0841, segment 20260220214732, layer on the surface, shown at twice its size. Published volume: 20250821151531. Scans: Vesuvius Challenge, CC BY-NC 4.0.", 24, y + 64)
cv2.imwrite(f"{HERE}/work/example.jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("OK" if same > 0.999 else "FAIL: this is not the expected picture")
sys.exit(0 if same > 0.999 else 1)
