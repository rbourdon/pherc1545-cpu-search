"""Which model direction looks at the written (inner) face of a patch?

side.py PATCH_DIR...   adds to meta.json
  "side":     {"written": "forward"|"reverse", "mirrored": bool, "inward": mean cosine, "agree": share}
  "contrast": per model, share of the patch (%) where predicted ink is above 110/255, on the written face and on the control

Papyrus rolls were written on the inner face. Calibrated on three public text segments (PHerc0841 w00 and
20260221022814, PHerc0139 w040): their mesh normal cross(du, dv) points away from the scroll centre (mean cosine -0.80 to
-0.81, 98-100% of points), and on both PHerc0841 segments the organisers' layers, on which the models read text "forward",
run against that normal, i.e. inward. render_seg.py stacks layers along +cross(du, dv), so for our patches:
  normal outward -> the written face is the "reverse" run, letters are the right way round
  normal inward  -> the written face is the "forward" run, letters come out mirrored left to right
The other direction is a control: anything it shows is not writing on that sheet.
"agree" under about 0.9 means the sheet folds back or sits near the centre, so don't trust the side there.
The centre is the centroid of the scan mask in each z slice (coarse, fine for a sign)."""
import sys, os, json, numpy as np, tifffile, zarr
KIT = os.path.dirname(os.path.abspath(__file__))

def side(cfg, mesh):
    X, Y, Z = [tifffile.imread(f"{mesh}/{a}.tif").astype(float) for a in "xyz"]
    ok = (X > 0) & (Y > 0) & (Z > 0); P = np.stack([X, Y, Z], -1); P[~ok] = np.nan
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    V = zarr.open_array(store=zarr.storage.FsspecStore.from_url(cfg["volume"].rstrip("/") + "/5", read_only=True), mode="r")
    f = 32 // 2 ** cfg.get("render_level", 0)
    zz = np.unique(np.linspace(Z[ok].min() / f, Z[ok].max() / f, 6).astype(int).clip(0, V.shape[0] - 1))
    C = np.array([np.argwhere(np.asarray(V[int(q)]) > 0).mean(0) * f for q in zz])
    v = np.stack([np.interp(Z / f, zz, C[:, 1]) - X, np.interp(Z / f, zz, C[:, 0]) - Y], -1); r = np.linalg.norm(v, axis=-1)
    dot = (n[..., :2] * v).sum(-1) / r; dot = dot[np.isfinite(dot)]; s = float(dot.mean())
    return dict(written="forward" if s > 0 else "reverse", mirrored=bool(s > 0), inward=round(s, 3),
                agree=round(float((np.sign(dot) == np.sign(s)).mean()), 3), radius_px=int(np.nanmedian(r[ok])))

def contrast(d, written, thr=110, q=8):
    from PIL import Image
    from scipy import ndimage as nd
    Image.MAX_IMAGE_PIXELS = None
    def load(f):
        im = Image.open(f).convert("L"); return np.asarray(im.resize((im.size[0] // q, im.size[1] // q), Image.BOX), float)
    v = nd.binary_closing(load(f"{d}/ct_mid.jpg") > 25, iterations=2); out = {}
    control = {"forward": "reverse", "reverse": "forward"}[written]
    for f in sorted(x for x in os.listdir(d) if x.startswith("ink_") and x.endswith("_forward.png")):
        n = f[4:-12]; a, b = (load(f"{d}/ink_{n}_{x}.png")[:v.shape[0], :v.shape[1]][v] for x in (written, control))
        out[n] = dict(written=round(100 * float((a > thr).mean()), 2), control=round(100 * float((b > thr).mean()), 2))
    return out

def update(cfg, d):
    m = json.load(open(f"{d}/meta.json")); m["side"] = side(cfg, f"{d}/mesh")
    if m.get("inks"): m["contrast"] = contrast(d, m["side"]["written"])
    t = f"{d}/.meta_side.tmp"; json.dump(m, open(t, "w"), indent=1); os.replace(t, f"{d}/meta.json")
    return m["side"], m.get("contrast")

if __name__ == "__main__":
    scrolls = json.load(open(f"{KIT}/scrolls.json"))
    for d in sys.argv[1:]:
        d = d.rstrip("/"); key = os.path.basename(os.path.dirname(d))
        r = update(scrolls[key], d) if os.path.exists(f"{d}/meta.json") else side(scrolls[key], f"{d}/mesh")
        print(key, os.path.basename(d), r, flush=True)
