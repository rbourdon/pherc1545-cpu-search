"""One mask per counted mark, as an UNREVIEWED CANDIDATE ink label, on the pixel grid of the mesh page_z13600.

  python make_masks.py --work WORKDIR     (needs the ink maps ink_rebuilt_*_front.npy of redraw_rebuilt.py)

A pixel is 255 where the mean of the two public readers on the rebuilt layers is over 0.5 inside the mark's outline box.
The grid has 8 pixels per mesh node: pixel (row, column) lies at node (row / 8, column / 8), so a mask has 8 times the mesh's
size. THE MASKS ARE CIRCULAR: they are drawn from the output of argus-v3 and reader-v4. A model trained on them learns what
those two already draw. They need a person's eye before anyone uses them as labels."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
from common import *
from draw import place_mask
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ap.add_argument("--work", required=True); a = ap.parse_args()
M = os.path.join(here, "meshes", "page_z13600"); g, ok, up = load_mesh(M); r, c = np.nonzero(ok); p, n, m = surface(M); q = np.mean([np.load(os.path.join(a.work, f"ink_rebuilt_{k}_front.npy")).astype("f4") for k in READERS], 0) > .5
out = os.path.join(here, "masks"); os.makedirs(out, exist_ok=True)
for k in json.load(open(os.path.join(here, "marks.json")))["marks"]:
    if k["rebuilt"] != "counted": continue
    x = q & place_mask(p, k["place"], m); l, nn = ndi.label(x); s = ndi.sum(x, l, range(1, nn + 1)); x = np.isin(l, 1 + np.nonzero(np.array(s) > 150)[0]); f = np.zeros((g.shape[0] * up, g.shape[1] * up), "u1"); f[r.min() * up:r.min() * up + x.shape[0], c.min() * up:c.min() * up + x.shape[1]] = x * 255
    Image.fromarray(f).save(os.path.join(out, f"candidate_unreviewed_mark_{k['id']}.png")); print(k["id"], f"{x.sum() * (UM / 1000) ** 2:.2f} mm2")
