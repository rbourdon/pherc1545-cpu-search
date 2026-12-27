"""Is there cracked ink under the bright marks of a patch? Usage: python -I cracks.py PATCH_DIR RENDER.npy

Dried ink on these scrolls can crack into thin dark lines that ignore the fibre directions (seen under the PHerc1545 letters).
This maps such lines in the raw 25-layer render, without any ink model, then asks of every mark that both models draw on the
written face: are there more of them inside the mark than 0.4 to 0.9 mm beside it (auc), and how often is the same shape, moved
0.8 to 2.6 mm away, as cracked (p)? Prints one line per mark, most cracked first, and saves cracks.json in PATCH_DIR.
Known answer: the PHerc1545 alpha gives auc 0.8 to 0.85 with p under 0.01. Holes, tears and creases score too, so look at the raw layers
(marks.py) of anything with a low p. A fail says almost nothing: only 12 % of known PHerc0841 strokes pass. About 60 s per patch."""
import json, os, sys, numpy as np
from PIL import Image
from scipy import ndimage as nd
Image.MAX_IMAGE_PIXELS = None
F = 2                                                         # the per-mark test runs at half size
G = lambda a, s: nd.gaussian_filter(a, s, truncate=3)


def crack_map(V):
    ok = nd.binary_closing(np.asarray(V[12]) > 0, iterations=3); core = nd.binary_erosion(ok, iterations=30); f = core.astype(np.float32)
    best = np.zeros(ok.shape, np.float32); wt = np.maximum(G(f, 12), .05); w40 = np.maximum(G(f, 40), .05); w20 = np.maximum(G(ok.astype(np.float32), 20), .05)
    for k in range(5, 20, 2):
        a = (V[k].astype(np.float32) + V[k + 1]) / 2; a[~ok] = 0; m = G(a, 20) / w20; a = (a - m) * ok / np.sqrt(np.maximum(G((a - m) ** 2 * ok, 40) / w40, 1))
        bad = nd.binary_dilation(a > 3.5, iterations=7) | nd.binary_dilation(nd.uniform_filter(a, 9) < -1.6, iterations=5)      # mineral grains, holes
        gy, gx = np.gradient(G(np.clip(a, -3, 3), 1.2)); yy, yx = np.gradient(gy); xx = np.gradient(gx, axis=1)
        d = np.sqrt(((xx - yy) / 2) ** 2 + yx ** 2); l1, l2 = (xx + yy) / 2 + d, (xx + yy) / 2 - d; th = .5 * np.arctan2(2 * yx, xx - yy)
        r = np.minimum(np.clip(l1 - 2 * np.abs(l2), 0, None), .25) * (core & ~bad)
        weave = np.arctan2(G(r * np.sin(4 * th), 40), G(r * np.cos(4 * th), 40)); M = G(r * (1 - np.cos(4 * th - weave)) / 2, 12) / wt; M[~core] = 0; best = np.maximum(best, M)
    return best


def test_marks(ink, M, um, lo=.6, hi=14):
    """ink: boolean marks, M: crack map (nan outside the sheet), both at half size. One row per mark of lo to hi mm2."""
    L, _ = nd.label(ink); px = um * 1e-3 * F; out = []
    for i, sl in enumerate(nd.find_objects(L), 1):
        area = (L[sl] == i).sum() * px * px
        if not lo <= area <= hi: continue
        w = tuple(slice(max(s.start - 100 // F, 0), s.stop + 100 // F) for s in sl); m = L[w] == i; K = M[w]; fin = np.isfinite(K)
        D = nd.distance_transform_edt(~m); ring = (D > 40 / F) & (D < 100 / F) & fin & ~ink[w]; q = m & fin
        if ring.sum() < 500 or q.sum() < .6 * m.sum(): continue
        auc = np.searchsorted(np.sort(K[ring]), K[q]).mean() / ring.sum(); obs = K[q].mean(); r, c = np.nonzero(L == i); null = []
        for dr in range(-200 // F, 200 // F + 1, 20 // F):
            for dc in range(-200 // F, 200 // F + 1, 20 // F):
                rr, cc = r + dr, c + dc; k = (rr >= 0) & (cc >= 0) & (rr < M.shape[0]) & (cc < M.shape[1])
                if np.hypot(dr, dc) < 90 / F or k.mean() < .8: continue
                v = M[rr[k], cc[k]]; g = np.isfinite(v)
                if g.mean() > .8: null.append(v[g].mean())
        if len(null) >= 40: out.append(dict(auc=round(float(auc), 2), p=round(float((np.array(null) >= obs).mean()), 3), mm2=round(float(area), 1), x=int(c.mean() * F), y=int(r.mean() * F)))
    return sorted(out, key=lambda t: (t["p"], -t["auc"]))


def main(pdir, render):
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import side
    pdir = pdir.rstrip("/"); cfg = json.load(open(f"{pdir}/meta.json"))["config"]; w = side.side(cfg, f"{pdir}/mesh")["written"]
    M = crack_map(np.load(render, mmap_mode="r"))[::F, ::F]; M[M <= 0] = np.nan
    I = [nd.uniform_filter(np.asarray(Image.open(f"{pdir}/ink_{m}_{w}.png").convert("L"), np.float32), F)[::F, ::F] for m in ("reader-v4", "argus-v3")]
    R = test_marks((I[0] > np.percentile(I[0], 96)) & (I[1] > np.percentile(I[1], 92)), M, cfg["um_per_px"]); json.dump(R, open(f"{pdir}/cracks.json", "w"), indent=0)
    for t in R: print(os.path.basename(pdir).split("_")[0], t)


if __name__ == "__main__": main(*sys.argv[1:3])
