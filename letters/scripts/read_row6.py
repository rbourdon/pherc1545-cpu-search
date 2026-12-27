"""Ink maps of the surface trace_row6 with the two false shapes, on both scans, for make_figures.py.

  python read_row6.py --villa VILLA/vesuvius/src --work WORKDIR6 [--weights DIR]

The published layers are cut from the public scan. The rebuilt ones are read from layers/row6."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
from redraw_rebuilt import place_stack

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--villa", required=True); ap.add_argument("--work", required=True); ap.add_argument("--weights"); ap.add_argument("--threads", type=int); a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); W = lambda f: os.path.join(a.work, f)
M = os.path.join(here, "meshes", "trace_row6"); p, n, m = surface(M); _, w, mw = place_stack(os.path.join(here, "layers", "row6"), M, bridged=True); m |= mw     # the blind readers saw small holes of this surface bridged, so they are bridged here too
np.save(W("layers_rebuilt.npy"), w)
if not os.path.exists(W("layers_published.npy")): np.save(W("layers_published.npy"), cut_layers(p, n, 10) * m)
v = np.load(W("layers_published.npy")); mv = m & (v[len(v) // 2] > 0)
for r in READERS:
    net = Reader(r, a.villa, a.weights or W("weights"), a.threads)
    for scan, x, k in (("published", v, mv), ("rebuilt", w, mw)):
        for s in ("front", "back"): t = time.time(); np.save(W(f"ink_{scan}_{r}_{s}.npy"), net.read(x, k, back=s == "back", log=False).astype("f2")); print(r, scan, s, f"{time.time() - t:.0f} s", flush=True)
