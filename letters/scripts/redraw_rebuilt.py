"""Redraw the main figure of the page at z 13600 from REBUILT layers: the stack in layers/page_z13600, or one you made
yourself with the rebuild tool (tool/) round the mesh meshes/page_z13600.

  python redraw_rebuilt.py --villa VILLA/vesuvius/src --work WORKDIR [--layers DIR] [--readers reader-v4 argus-v3]

--layers DIR holds 00.tif to NN.tif (one voxel apart, middle layer on the mesh), mask.tif (the real pixels) and settings.json.
Read from settings.json when they are there: "row0", "col0" = pixel of the full mesh grid where the stack begins (8 pixels per
node, default: the first real node), "low_index" = "in" or "out" (default "in": layer 00 is the deepest one in the papyrus).
--compare FOLDER takes the work folder of redraw_published.py and draws both scans in one figure."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
from page_figure import page_figure, mark_numbers


def place_stack(folder, mesh, bridged=False):
    """the stack on the pixel grid of surface(mesh): points, layers, mask. bridged keeps pixels over holes of the mesh that the rebuild filled"""
    p, n, m = surface(mesh); v, k, s = load_stack(folder); a, ok, up = load_mesh(mesh); r, c = np.nonzero(ok)
    if s.get("low_index", "in") == "out": v = v[::-1]
    r0, c0 = int(s.get("row0", r.min() * up)) - r.min() * up, int(s.get("col0", c.min() * up)) - c.min() * up; H, W = v.shape[1:]
    R, C = slice(max(r0, 0), min(r0 + H, m.shape[0])), slice(max(c0, 0), min(c0 + W, m.shape[1])); q = np.s_[R.start - r0:R.stop - r0, C.start - c0:C.stop - c0]
    out = np.zeros((len(v),) + m.shape, "u1"); real = np.zeros(m.shape, bool); out[:, R, C] = v[(slice(None),) + q]; real[R, C] = k[q]; return p, out, real if bridged else real & m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--mesh", default=os.path.join(here, "meshes", "page_z13600")); ap.add_argument("--marks", default=os.path.join(here, "marks.json")); ap.add_argument("--layers", default=os.path.join(here, "layers", "page_z13600"))
    ap.add_argument("--villa", required=True); ap.add_argument("--work", required=True); ap.add_argument("--weights", default=None); ap.add_argument("--readers", nargs="+", default=["reader-v4", "argus-v3"]); ap.add_argument("--threads", type=int, default=None); ap.add_argument("--compare", default=None)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); W = lambda f: os.path.join(a.work, f); t0 = time.time()
    p, v, m = place_stack(a.layers, a.mesh); print("layers", v.shape, f"{m.sum() * (UM / 1e4) ** 2:.2f} cm2 of real pixels", flush=True); maps = {}
    for r in a.readers:
        net = None
        for side in ("front", "back"):
            f = W(f"ink_rebuilt_{r}_{side}.npy")
            if not os.path.exists(f): net = net or Reader(r, a.villa, a.weights or W("weights"), a.threads); np.save(f, net.read(v, m, back=side == "back").astype("f2"))
            maps[r, side] = np.load(f).astype("f4")
        print(r, f"{time.time() - t0:.0f} s", flush=True)
    marks = json.load(open(a.marks)); mid = lambda x: x[len(x) // 2 - 1:len(x) // 2 + 2].mean(0); P = [("Rebuilt layer on the surface", mid(v), "layer", "rebuilt")] + [(f"Rebuilt, ink reader {r}, front", maps[r, "front"], "ink", "rebuilt") for r in a.readers]
    if a.compare:
        o = np.load(os.path.join(a.compare, "layers_published.npy")); P = [("Published scan 20250821151648, layer on the surface", mid(o), "layer", "published", o[len(o) // 2] > 0), P[0]] + [k for r, x in zip(a.readers, P[1:]) for k in ((f"Published, ink reader {r}, front", np.load(os.path.join(a.compare, f"ink_published_{r}_front.npy")).astype("f4"), "ink", "published", o[len(o) // 2] > 0), x)]
    page_figure(W("page_rebuilt.png"), p, surface(a.mesh)[2], [k if len(k) == 5 else k + (m,) for k in P], marks); mark_numbers(p, m, maps, marks, W("numbers_rebuilt.csv")); print("done,", W("page_rebuilt.png"), f"{time.time() - t0:.0f} s")
