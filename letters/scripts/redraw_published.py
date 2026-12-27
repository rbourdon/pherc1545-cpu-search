"""Redraw the main figure of the page at z 13600 from public data only: the published scan, the mesh in this folder and
two public ink readers. Nothing of our rebuild is used. For a computer with 4 cores and 16 GB of memory, no graphics card.

  python redraw_published.py --villa VILLA/vesuvius/src --work WORKDIR [--readers reader-v4 argus-v3] [--half 10]

What it does
1. cuts 21 layers round the mesh out of the public OME-Zarr of scan 20250821151648, over https (about 0.5 GB of traffic)
2. downloads the readers' weights from Hugging Face and checks their checksums
3. reads the page from the front and, as a control, from the back
4. draws WORKDIR/page_published.png with the outlines of the marks of marks.json, a 1 cm bar and the scan coordinates,
   and prints for each mark the ink from the front (mm2 over 0.5) and the share of it that also shows from the back
Every step leaves its result in WORKDIR and is skipped when it is there already."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from common import *
from page_figure import page_figure, mark_numbers

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--mesh", default=os.path.join(here, "meshes", "page_z13600")); ap.add_argument("--marks", default=os.path.join(here, "marks.json"))
ap.add_argument("--volume", default=VOLUME); ap.add_argument("--villa", required=True); ap.add_argument("--work", required=True); ap.add_argument("--weights", default=None)
ap.add_argument("--readers", nargs="+", default=["reader-v4", "argus-v3"]); ap.add_argument("--half", type=int, default=10); ap.add_argument("--threads", type=int, default=None)
a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); W = lambda f: os.path.join(a.work, f); t0 = time.time()
p, n, m = surface(a.mesh)
if not os.path.exists(W("layers_published.npy")): np.save(W("layers_published.npy"), cut_layers(p, n, a.half, a.volume) * m)
v = np.load(W("layers_published.npy")); m &= v[len(v) // 2] > 0; print("layers", v.shape, f"{time.time() - t0:.0f} s", flush=True)
maps = {}
for r in a.readers:
    net = None
    for side in ("front", "back"):
        f = W(f"ink_published_{r}_{side}.npy")
        if not os.path.exists(f): net = net or Reader(r, a.villa, a.weights or W("weights"), a.threads); np.save(f, net.read(v, m, back=side == "back").astype("f2"))
        maps[r, side] = np.load(f).astype("f4")
    print(r, f"{time.time() - t0:.0f} s", flush=True)
marks = json.load(open(a.marks)); page_figure(W("page_published.png"), p, m, [("Published scan 20250821151648, layer on the surface", v[len(v) // 2 - 1:len(v) // 2 + 2].mean(0), "layer", "published")] + [(f"Ink reader {r}, front", maps[r, "front"], "ink", "published") for r in a.readers], marks)
mark_numbers(p, m, maps, marks, W("numbers_published.csv")); print("done,", W("page_published.png"), f"{time.time() - t0:.0f} s")
