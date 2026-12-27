"""The false circles of a first version of this tool, and the fix.   python draw.py [circles.jpg]     about three minutes on 4 cores

A filtered detector row doesn't stop where the detector stops: it runs on, fading, beyond the edge. A point that falls just outside
the detector in some views still needs that faint part. Leaving it out makes every circle round the rotation axis on which the
points start to leave a scan's detector a small step in brightness, which on a sheet looks like a straight tear. This draws one
slice of PHerc1545 across the circle of radius 1546, without and with the part beyond the edge, and measures the step."""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import backproject
import remote

SLICE, RADIUS, SIDE, CIRCLE = 13600, 1546, 640, 1546.0
scan = backproject.Scan(os.path.join(HERE, "..", "..", "geometry", "PHerc1545.npz"))
y, x = np.meshgrid(np.arange(SIDE) - SIDE / 2, np.arange(SIDE) - SIDE / 2 + RADIUS, indexing="ij")  # from the rotation axis, rebuilt frame
z = np.full(x.size, SLICE, "f4")
pictures = [scan.rebuild(x.ravel(), y.ravel(), z, tail_every=t).sum(0).reshape(x.shape) for t in (0, 8)]

# the same slice of the published volume, turned back into the rebuilt frame's places
m = np.array(scan.info["published_to_rebuilt"])
at = np.linalg.solve(m[:, :3], np.stack([x.ravel(), y.ravel(), z]) - m[:, 3:])[::-1]
lo, hi = np.floor(at.min(1)).astype(int) - 1, np.ceil(at.max(1)).astype(int) + 2
box = remote.PublishedVolume(scan.info["published_volume"]).box(lo, hi)
published = nd.map_coordinates(box, at - lo[:, None], order=1, output="f4").reshape(x.shape)

r = np.hypot(x, y)
lost = pictures[1] - pictures[0]  # what the first version left out
print("what the first version left out, mean by distance from the axis (1/cm):")
for a in range(1500, 1600, 10):
    ring = (r >= a) & (r < a + 10)
    print(f"  {a} to {a + 10} voxels: {lost[ring].mean():+.4f}")
inside, outside = (r > CIRCLE - 12) & (r < CIRCLE - 2), (r > CIRCLE + 2) & (r < CIRCLE + 12)
spread = pictures[1][(r > CIRCLE - 40) & (r < CIRCLE + 40)].std()
print(f"step across the circle: {lost[outside].mean() - lost[inside].mean():+.4f} 1/cm; the papyrus itself varies by {spread:.4f} (one standard deviation)")

lo, hi = np.percentile(pictures[1], [1, 99])
grey = lambda a, lo, hi: cv2.cvtColor(np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype("u1"), cv2.COLOR_GRAY2BGR)
soft = cv2.GaussianBlur(lost, (0, 0), 1)
panels = [grey(pictures[0] + np.median(lost), lo, hi), grey(pictures[1], lo, hi), grey(soft, *np.percentile(soft, [1, 99])), grey(published, *np.percentile(published[published > 0], [1, 99]))]
titles = ("First version, brightness matched", "With the part beyond the edge", "Difference, contrast raised", "Published volume")
page = np.full((SIDE + 170, 4 * SIDE + 5 * 24, 3), 22, np.uint8)
write = lambda text, x, y, size=0.75: cv2.putText(page, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (235, 235, 235), 2, cv2.LINE_AA)
for i, (panel, title) in enumerate(zip(panels, titles)):
    left = 24 + i * (SIDE + 24)
    page[56 : 56 + SIDE, left : left + SIDE] = panel
    write(title, left, 38, 0.9)
cm = round(10000 / 9.362)
cv2.rectangle(page, (24, SIDE + 76), (24 + cm, SIDE + 84), (245, 245, 245), -1)
write("1 cm", 36 + cm, SIDE + 90)
write(f"PHerc1545, slice {SLICE} of the rebuilt frame, {SIDE} voxels wide, centred {RADIUS} voxels right of the rotation axis. Published volume: 20250821151648. Scans: Vesuvius Challenge, CC BY-NC 4.0.", 24, SIDE + 134, 0.8)
cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/circles.jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 92])
