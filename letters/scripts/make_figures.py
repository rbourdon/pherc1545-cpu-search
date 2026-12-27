"""Draw every figure of this folder from the work folders of redraw_published.py and redraw_rebuilt.py.

  python make_figures.py --work WORKDIR [--row6 WORKDIR6] [--only page strips]

WORKDIR   layers_published.npy, ink_published_*.npy (redraw_published.py) and ink_rebuilt_*.npy (redraw_rebuilt.py)
WORKDIR6  the same for the surface trace_row6, which carries the false shapes 6.1 and 6.2 (made by read_row6.py)"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from common import *
from draw import *
from page_figure import page_figure
from redraw_rebuilt import place_stack

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--work", required=True); ap.add_argument("--row6"); ap.add_argument("--out", default=os.path.join(here, "figures")); ap.add_argument("--only", nargs="+", default=["page", "strips", "maps"]); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); marks = json.load(open(os.path.join(here, "marks.json"))); N = json.load(open(os.path.join(here, "tables", "numbers.json"))); MESH = os.path.join(here, "meshes", "page_z13600")
RD = [("argus-v3", "argus-v3"), ("reader-v4", "reader-v4")]
label = lambda i, s: "/".join(N[i][s]["names"][:3]) if N.get(i, {}).get(s, {}).get("names_k", 0) > 1 else ""


def load(work, scan): return {(r, s): np.load(os.path.join(work, f"ink_{scan}_{r}_{s}.npy")).astype("f4") for r, _ in RD for s in ("front", "back")}


p, vr, mr = place_stack(os.path.join(here, "layers", "page_z13600"), MESH); vp = np.load(os.path.join(a.work, "layers_published.npy")); mp = surface(MESH)[2] & (vp[len(vp) // 2] > 0)
mid = lambda v: v[len(v) // 2 - 1:len(v) // 2 + 2].mean(0); A = dict(published=(vp, mp, load(a.work, "published")), rebuilt=(vr, mr, load(a.work, "rebuilt")))

if "maps" in a.only:                       # the ink maps as 8-bit pictures on the pixel grid of surface(page_z13600): 255 = certain ink, 0 = none or not covered
    from PIL import Image as I8
    os.makedirs(os.path.join(here, "maps"), exist_ok=True)
    for s in A:
        for (r, e), x in A[s][2].items(): I8.fromarray(np.uint8(np.round(np.clip(x, 0, 1) * 255))).save(os.path.join(here, "maps", f"page_z13600_{s}_{r}_{e}.png"))

if "page" in a.only:
    nm = {s: {k["id"]: label(k["id"], s) for k in marks["marks"] if k[s] == "counted"} for s in ("published", "rebuilt")}; T = dict(published="Published scan 20250821151648", rebuilt="Rebuilt layers")
    P = [(T[s] + ", layer on the surface", mid(A[s][0]), "layer", s, A[s][1]) for s in A] + [(f"{T[s]}, ink reader {r}, front", A[s][2][r, "front"], "ink", s, A[s][1]) for r in ("reader-v4", "argus-v3") for s in A]
    page_figure(os.path.join(a.out, "page_z13600.png"), p, mp, P, marks, title="PHerc1545, page at z 13600: seven marks pass our rules on rebuilt layers, five on the published scan", names=nm, footer="A letter beside a number is the name most fresh readers (instances of one AI model) gave that mark on that scan. No papyrologist has seen the page. Only four marks on each scan ever score better than a known false shape.")
    B = [(f"{T[s]}, {r}, back", A[s][2][r, "back"], "ink", s, A[s][1]) for r in ("reader-v4", "argus-v3") for s in A]
    page_figure(os.path.join(a.out, "page_z13600_from_behind.png"), p, mp, B, marks, title="The same page read from behind. This is the control: the marks should vanish.")


def strip(k, p, A, out, note):
    """published and rebuilt, one above the other: ink front and back of both readers, then raw layers -3 to +2"""
    m0 = A["published"][1]; q = place_mask(p, k["place"], m0); r, c = np.nonzero(q); g = 45; s = np.s_[max(r.min() - g, 0):r.max() + g, max(c.min() - g, 0):c.max() + g]; h, w = q[s].shape
    PW = 330; f = PW / w; PH = round(h * f); L, G, TT = 24, 12, 175; rowh = PH + 40; im = Image.new("RGB", (L * 2 + 6 * PW + 5 * G, TT + 4 * rowh + 2 * 34 + 100), PAPER); d = ImageDraw.Draw(im)
    x0, x1, z0, z1 = k["place"]
    d.text((L, 14), f"Mark {k['id']}" if "false" not in k["id"] else f"False shape {k['id'][6:]}", font=font(38, True), fill=INK); d.text((L, 66), f"x {x0} to {x1}, z {z0} to {z1} in voxels of the published scan", font=font(23), fill=GREY); d.text((L, 100), note, font=font(23), fill=INK); y = TT
    for scan, name in (("published", "Published scan 20250821151648"), ("rebuilt", "Rebuilt layers")):
        v, m, I = A[scan]; ms = m[s]; d.text((L, y + 14), name, font=font(26, True), fill=INK, anchor="lm"); y += 34; b = len(v) // 2; box = v[b - 3:b + 3][(slice(None),) + s]; lo, hi = np.percentile(box[:, ms], (1, 99.5)) if ms.any() else (0, 1)
        raw = lambda x: np.uint8(np.clip((x.astype("f4") - lo) / max(hi - lo, 1), 0, 1) * 235 * ms + 10 * ms)
        P1 = [("layers -1 to +1, outline", raw(mid(v)[s]), True)] + [(f"{r}, {e}", ink(I[r, e][s], ms), False) for r, _ in RD for e in ("front", "back")]
        for P in (P1, [(f"raw layer {i:+d}" if i else "raw layer 0, the surface", raw(v[b + i][s]), False) for i in range(-3, 3)]):
            for j, (t, x, o) in enumerate(P):
                X = L + j * (PW + G); e = fit(x, PW); e = e.crop((0, 0, PW, PH))
                if o: on = k.get(scan) == "counted"; outline(e, q[s], GREEN if on else ORANGE, 3, dash=not on)
                im.paste(e, (X, y + 30)); d.text((X, y + 14), t, font=font(20), fill=GREY, anchor="lm")
            y += rowh
    bar(d, (L, y + 26), 10, 1000 / UM * f, "1 cm", size=24); d.text((L, y + 58), "Ink maps: black = a computer program takes it for ink. Raw layers: one voxel (9.4 um) apart, plus = towards the reader, bright = dense.", font=font(20), fill=GREY); im.save(out, quality=92)


if "strips" in a.only:
    def note(k, i):
        w = {"counted": "counted", "out": "not counted", "passes, not counted": "passes, lone upright, not counted"}; t = []
        for s in ("published", "rebuilt"):
            n = N.get(i, {}).get(s)
            if n and n["n"]: t.append(f"{s}: {w.get(k.get(s), 'false shape')}, ink scores {' '.join(map(str, n['ink']))}, " + (f"{label(i, s)} from {n['names_k']} of {n['n']} readers" if label(i, s) else "no shared name"))
        return "  |  ".join(t) if len("  |  ".join(t)) < 170 else "\n".join(t)
    for k in marks["marks"]:
        if k["id"] in ("1.2", "1.3", "1.4", "2.1", "2.2", "2.3", "2.4", "5.1", "1.1", "2.5", "4.3", "5.3"): strip(k, p, A, os.path.join(a.out, f"mark_{k['id']}_{'counted' if 'counted' in (k['rebuilt'], k['published']) else 'not_counted'}.jpg"), note(k, k["id"]))
    if a.row6 and os.path.exists(os.path.join(a.row6, "ink_rebuilt_reader-v4_back.npy")):
        M6 = os.path.join(here, "meshes", "trace_row6"); p6, _, m6 = surface(M6); v6 = np.load(os.path.join(a.row6, "layers_published.npy")); w6 = np.load(os.path.join(a.row6, "layers_rebuilt.npy"))
        m6 |= w6[len(w6) // 2] > 0; A6 = dict(published=(v6, m6 & (v6[len(v6) // 2] > 0), load(a.row6, "published")), rebuilt=(w6, m6 & (w6[len(w6) // 2] > 0), load(a.row6, "rebuilt")))
        for f in marks["false_shapes"][:2]: strip(dict(f, id="false " + f["id"]), p6, A6, os.path.join(a.out, f"false_shape_{f['id']}.jpg"), note(f, f["id"]))
print("\n".join(sorted(os.listdir(a.out))))
