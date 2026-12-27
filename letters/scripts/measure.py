"""Rule 5 measured again from public data: how much of the front ink shows from behind, over five reading depths?

  python measure.py --villa VILLA/vesuvius/src --work WORKDIR [--weights DIR]     about 25 minutes on 4 cores

Published scan, one-piece mesh page_z13600, reader argus-v3 at depths -4, -2, 0, +2, +4 voxels. Inside a mark's box the
outline is where the front, averaged over the depths, is over 0.5. Back % = back level over front level inside the outline,
both above the level of blank papyrus. "Flat" depths are those where the front is within 5 % of its best. The rule takes the
mean over the flat depths, at most 25 %. The marks were judged on separate traces (measured.json); this is one more
surface, so the numbers differ a little. Writes tables/back_over_depths.csv."""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
from draw import place_mask
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ap.add_argument("--villa", required=True); ap.add_argument("--work", required=True); ap.add_argument("--weights"); ap.add_argument("--threads", type=int); a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); W = lambda f: os.path.join(a.work, f)
p, n, m = surface(os.path.join(here, "meshes", "page_z13600"))
if not os.path.exists(W("layers_deep.npy")): np.save(W("layers_deep.npy"), cut_layers(p, n, 12) * m)
v = np.load(W("layers_deep.npy")); m &= v[12] > 0; D = (-4, -2, 0, 2, 4); net = None; F, B = {}, {}
for d in D:
    for g, s in ((F, "front"), (B, "back")):
        f = W(f"argus_{d:+d}_{s}.npy")
        if not os.path.exists(f): net = net or Reader("argus-v3", a.villa, a.weights or W("weights"), a.threads); np.save(f, net.read(v, m, back=s == "back", shift=d, log=False).astype("f2")); print("depth", d, s, flush=True)
        g[d] = np.load(f).astype("f4")
U = np.mean([F[d] for d in D], 0); blank = m & (U < .3); w = csv.writer(open(os.path.join(here, "tables", "back_over_depths.csv"), "w", newline="")); w.writerow(["mark", "status_published"] + [f"front_{d:+d}" for d in D] + [f"back_percent_{d:+d}" for d in D] + ["mean_on_flat_depths", "worst_flat_depth", "within_25_percent"])
for k in json.load(open(os.path.join(here, "marks.json")))["marks"]:
    o = place_mask(p, k["place"], m) & (U > .5)
    if o.sum() < 1000: continue
    f = np.array([F[d][o].mean() for d in D]); fr = f - [np.median(F[d][blank]) for d in D]; b = np.array([max(0, B[d][o].mean() - np.median(B[d][blank])) for d in D]) / fr * 100; q = f >= .95 * f.max(); x = b[q].mean()
    r = [k["id"], k["published"]] + [f"{t:.2f}" for t in f] + [f"{t:.0f}" for t in b] + [f"{x:.0f}", f"{b[q].max():.0f}", "yes" if x <= 25 else "NO"]; w.writerow(r); print(*r, flush=True)
