"""What does the raw CT show under the strongest ink marks of a patch?

marks.py PATCH_DIR [RENDER.npy] [N]    after sweep.py and upright.py; about 10 s per patch
Writes in PATCH_DIR:
  read_<model>.jpg  the written face only (side.py decides which), scroll z up, mirrored back when needed
  marks.jpg         with RENDER.npy (the 25-layer stack sweep.py leaves in its work folder): the N strongest marks that both
                    models draw, away from the mask edge, each beside the raw CT at layers 6, 9, 12 (outlined), 15, 18.
                    Left column: reader-v4 in red, argus-v3 in cyan, both = white. Each crop is 3.2 mm wide.
Seen on PHerc0125 and PHerc0191: marks sit on holes with bright rims, foam-like charred tissue, tears and mineral grains.
Cracked ink (PHerc1545 find_s001) looks different: thin dark cracks at odd angles on otherwise smooth papyrus."""
import sys, os, json, numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as nd
KIT = os.path.dirname(os.path.abspath(__file__)); Image.MAX_IMAGE_PIXELS = None
MODELS = ("reader-v4", "argus-v3")

def written(d):
    m = json.load(open(f"{d}/meta.json"))
    if "side" in m: return m["side"]
    sys.path.insert(0, KIT); import side
    return side.update(json.load(open(f"{KIT}/scrolls.json"))[os.path.basename(os.path.dirname(d))], d)[0]

def read_views(d, s):
    for m in MODELS:
        f = f"{d}/upright_{m}_{s['written']}.jpg"
        if os.path.exists(f):
            im = Image.open(f).convert("L"); (ImageOps.mirror(im) if s["mirrored"] else im).save(f"{d}/read_{m}.jpg", quality=88)

def marks(d, s, render, N=6, thr=0.4, q=170, S=330):
    V = np.load(render, mmap_mode="r")
    a, b = (np.asarray(Image.open(f"{d}/ink_{m}_{s['written']}.png").convert("L"), np.float32) / 255 for m in MODELS)
    g = np.sqrt(a * b); core = nd.distance_transform_edt(nd.binary_closing(np.asarray(V[12]) > 0, iterations=3)) > 25
    lab, _ = nd.label(g > thr); C = []; H, W = g.shape
    for i, o in enumerate(nd.find_objects(lab), 1):
        m = lab[o] == i
        if m.sum() >= 1200 and (core[o] & m).sum() > 0.6 * m.sum(): C.append((float(g[o][m].sum()), int(m.sum()), o))
    C.sort(key=lambda c: -c[0]); C = C[:N]; flip = (lambda z: z[:, ::-1]) if s["mirrored"] else (lambda z: z)
    out = Image.new("RGB", (6 * (S + 2), max(1, len(C)) * (S + 2))); D = ImageDraw.Draw(out)
    for r, (_, A, o) in enumerate(C):
        cy, cx = (min(max((o[k].start + o[k].stop) // 2, q), n - q) for k, n in ((0, H), (1, W))); w = (slice(cy - q, cy + q), slice(cx - q, cx + q))
        e = g[w] > thr; e &= ~nd.binary_erosion(e)
        for c, t in enumerate((None, 6, 9, 12, 15, 18)):
            if t is None: rgb = np.stack([a[w], b[w], b[w]], -1) * 255
            else:
                x = V[t - 1:t + 1, w[0], w[1]].astype(np.float32).mean(0); lo, hi = np.percentile(x[x > 0], [1, 99.5]) if (x > 0).any() else (0, 1)
                rgb = np.stack([((x - lo) / (hi - lo + 1e-6) * 255).clip(0, 255)] * 3, -1)
                if t == 12: rgb[e] = [255, 60, 60]
            out.paste(Image.fromarray(flip(rgb).astype(np.uint8).copy()).resize((S, S), Image.BICUBIC), (c * (S + 2), r * (S + 2)))
        D.text((4, r * (S + 2) + 4), f"{r + 1}: x{cx} y{cy} {A * 0.009362 ** 2:.1f} mm2", fill=(255, 255, 0))
    out.save(f"{d}/marks.jpg", quality=88); return len(C)

if __name__ == "__main__":
    d = sys.argv[1].rstrip("/"); s = written(d); read_views(d, s)
    n = marks(d, s, sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6) if len(sys.argv) > 2 else None
    print(os.path.basename(d), s, "marks", n, flush=True)
