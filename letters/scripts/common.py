"""Shared parts of the scripts in this folder: read a mesh, cut layers out of a scan, run a public ink reader, draw.

Conventions
- A mesh is a tifxyz folder: x.tif, y.tif, z.tif (voxels of the scan named in meta.json) and meta.json with "scale".
  A node with a value of 0 or less is a hole.
- A layer stack is uint8 (layers, rows, columns), one pixel per voxel of the scan (9.362 um). The middle layer lies on
  the mesh. Layer +1 is one voxel further out of the papyrus, on the reader's side; layer -1 is one voxel into it.
- FRONT means the written side facing the ink reader, BACK the same layers in the opposite order.
"""
import concurrent.futures as cf, contextlib, hashlib, io, json, os, sys, types
import numpy as np, tifffile, cv2
from scipy import ndimage as ndi

UM = 9.362
VOLUME = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr"
READERS = {  # public weights, MIT licence: repository, file, revision and checksum we used
    "argus-v3": ("ruiconte/argus-v3", "argus-v3.pth", "dc8eaad65adda3722a8c57d93fb5cb98811e845b", "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
    "reader-v4": ("domenicor046/reader-v4", "reader-v4.pth", "56c942feb458384fc0c7848934f67f3c6d393aaf", "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"),
}
VILLA_COMMIT = "adbc99aab32a9b3c960b4da54c25d2ccc8247433"


# ---------------------------------------------------------------- mesh and layers
def load_mesh(folder):
    """nodes (rows, columns, xyz) as float32, which nodes are real, voxels between nodes"""
    a = np.stack([tifffile.imread(os.path.join(folder, k + ".tif")).astype("f4") for k in "xyz"], -1)
    step = round(1 / json.load(open(os.path.join(folder, "meta.json")))["scale"][0])
    return a, (a > 0).all(-1), step


def fill_holes(a, ok):
    """Bridge holes by relaxing them to a smooth surface; real nodes stay where they are."""
    if ok.all(): return a
    a = a.copy(); i = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); a = a[tuple(i)]
    for _ in range(400):
        s = np.stack([cv2.blur(a[..., k], (3, 3)) for k in range(3)], -1); a[~ok] = s[~ok]
    return a


def surface(folder, box=None):
    """points and unit normals at one pixel per voxel. box = rows and columns of nodes (r0, r1, c0, c1).
    Returns points (H, W, xyz), normals, mask of pixels the mesh really covers."""
    a, ok, up = load_mesh(folder)
    if box is None:
        r, c = np.nonzero(ok); box = (r.min(), r.max() + 1, c.min(), c.max() + 1)
    r0, r1, c0, c1 = box; a, ok = fill_holes(a[r0:r1, c0:c1], ok[r0:r1, c0:c1]), ok[r0:r1, c0:c1]
    H, W = (a.shape[0] - 1) * up + 1, (a.shape[1] - 1) * up + 1
    g = np.meshgrid(np.arange(H) / up, np.arange(W) / up, indexing="ij")
    p = np.stack([cv2.GaussianBlur(ndi.map_coordinates(a[..., k], g, order=1).astype("f4"), (0, 0), up / 2) for k in range(3)], -1)
    m = ndi.map_coordinates(ok.astype("f4"), g, order=1) > .99
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return p, n, m


def cut_layers(p, n, half, url=VOLUME, tile=192, threads=8, log=True):
    """Layers -half to +half of the scan along the normals, trilinear, straight from the public OME-Zarr."""
    import zarr
    vol = zarr.open_array(store=zarr.storage.FsspecStore.from_url(url.rstrip("/") + "/0", read_only=True), mode="r") if url.startswith("http") else zarr.open_array(url.rstrip("/") + "/0", mode="r")
    H, W = p.shape[:2]; out = np.zeros((2 * half + 1, H, W), "u1"); d = np.arange(-half, half + 1, dtype="f4")
    def one(t):
        r, c = t; s = np.s_[r:r + tile, c:c + tile]
        q = p[s][None] - n[s][None] * d[:, None, None, None]          # layer +1 lies against the normal (out of the papyrus)
        q = q[..., ::-1]; lo = np.maximum(np.floor(q.reshape(-1, 3).min(0)).astype(int) - 1, 0); hi = np.minimum(np.ceil(q.reshape(-1, 3).max(0)).astype(int) + 2, vol.shape)
        if (hi <= lo).any(): return
        v = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        out[(slice(None),) + s] = np.clip(np.round(ndi.map_coordinates(v, np.moveaxis(q - lo, -1, 0), order=1, output="f4")), 0, 255)
    T = [(r, c) for r in range(0, H, tile) for c in range(0, W, tile)]
    with cf.ThreadPoolExecutor(threads) as ex:
        for i, _ in enumerate(ex.map(one, T), 1):
            if log and i % 20 == 0: print(f"  layers: {i} of {len(T)} tiles", flush=True)
    return out


def load_stack(folder):
    """A stack as written by the rebuild tool or by save_stack: 00.tif to NN.tif, mask.tif, settings.json."""
    f = sorted(k for k in os.listdir(folder) if k[:-4].isdigit() and k.endswith(".tif")); v = np.stack([tifffile.imread(os.path.join(folder, k)) for k in f])
    j = os.path.join(folder, "settings.json"); m = os.path.join(folder, "mask.tif")
    return v, (tifffile.imread(m) > 0) if os.path.exists(m) else (v[len(v) // 2] > 0), json.load(open(j)) if os.path.exists(j) else {}


def save_stack(folder, v, mask, settings):
    os.makedirs(folder, exist_ok=True)
    for i, x in enumerate(v): tifffile.imwrite(os.path.join(folder, f"{i:02d}.tif"), x, compression="zlib", predictor=True)
    tifffile.imwrite(os.path.join(folder, "mask.tif"), np.uint8(mask) * 255, compression="zlib"); json.dump(settings, open(os.path.join(folder, "settings.json"), "w"), indent=1)


# ---------------------------------------------------------------- public ink readers
def get_weights(name, cache):
    from huggingface_hub import hf_hub_download
    repo, f, rev, want = READERS[name]; p = os.path.join(cache, f)
    if not os.path.exists(p): p = hf_hub_download(repo, f, revision=rev, local_dir=cache)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if got != want: raise SystemExit(f"{p}: checksum {got}, expected {want}")
    return p


class Reader:
    """A hybrid 3D and 2D network of the ink_9um family, run on the CPU with the organisers' own model code (villa, MIT).
    villa = the folder vesuvius/src of a checkout of github.com/ScrollPrize/villa at VILLA_COMMIT."""
    def __init__(self, name, villa, cache, threads=None):
        import torch
        torch.set_num_threads(threads or os.cpu_count())
        if "vesuvius" not in sys.modules:              # only the model code is needed, not the package's readers of volumes
            k = types.ModuleType("vesuvius"); k.__path__ = [os.path.join(villa, "vesuvius")]; sys.modules["vesuvius"] = k
            v = types.ModuleType("vc_reader"); v.__path__ = []; sys.modules["vc_reader"] = v
            for s in ("transforms", "images", "reader"): x = types.ModuleType("vc_reader." + s); sys.modules["vc_reader." + s] = x; setattr(v, s, x)
            sys.modules["vc_reader.reader"].ZarrWriter = object; sys.path.insert(0, villa)
        from vesuvius.ink_detection.models.checkpoint import select_inference_weights, config_from_checkpoint
        from vesuvius.ink_detection.models.model import make_model
        ck = torch.load(get_weights(name, cache), map_location="cpu", weights_only=True)      # weights_only: no code inside the file is run
        loss = ck["config"].get("loss")
        if isinstance(loss, dict) and isinstance(loss.get("terms"), list):                   # the loss isn't used for reading; keep only terms this checkout knows
            loss["terms"] = [t for t in loss["terms"] if t.get("name") == "LabelSmoothedDCAndBCELoss"] or [{"name": "LabelSmoothedDCAndBCELoss", "weight": 1.0}]
        with contextlib.redirect_stdout(io.StringIO()): self.net = make_model(config_from_checkpoint(ck))      # it prints its whole configuration
        sd = select_inference_weights(ck)[1]
        self.net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}, strict=True); self.net.eval()
        ps = ck["config"].get("patch_size", [17, 128, 128]); self.name, self.depth, self.size, self.torch = name, int(ps[0]), int(ps[1]), torch

    def read(self, stack, mask, back=False, shift=0, log=True):
        """chance of ink, 0 to 1, for every pixel. shift moves the reading window by that many layers (+ = out of the papyrus)."""
        t, D, P = self.torch, self.depth, self.size; c = len(stack) // 2 + shift; s = stack[c - D // 2:c + D // 2 + 1]
        if len(s) != D: raise SystemExit(f"{self.name} needs {D} layers round layer {shift:+d}")
        s = np.ascontiguousarray(s[::-1] if back else s); H0, W0 = mask.shape; pad = ((0, max(P - H0, 0)), (0, max(P - W0, 0)))
        s = np.pad(s, ((0, 0),) + pad, mode="symmetric"); m = np.pad(mask, pad, mode="symmetric"); H, W = m.shape
        cuts = lambda n: sorted(set(list(range(0, n - P + 1, P // 2)) + [n - P])); w = np.outer(np.hanning(P + 2)[1:-1], np.hanning(P + 2)[1:-1]).astype("f4") + 1e-4
        acc = np.zeros((H, W), "f4"); cnt = acc.copy(); Q = [(r, q) for r in cuts(H) for q in cuts(W) if m[r:r + P, q:q + P].mean() > .01]
        for i, (r, q) in enumerate(Q, 1):
            x = robust_norm(s[:, r:r + P, q:q + P])
            with t.inference_mode(): y = self.net(t.from_numpy(x)[None, None])
            if isinstance(y, dict): y = y.get("ink", next(iter(y.values())))
            if isinstance(y, (list, tuple)): y = y[0]
            acc[r:r + P, q:q + P] += t.sigmoid(y.float()).numpy().reshape(-1, P, P)[-1] * w; cnt[r:r + P, q:q + P] += w
            if log and i % 40 == 0: print(f"  {self.name}: {i} of {len(Q)} windows", flush=True)
        return (np.where(cnt > 0, acc / np.maximum(cnt, 1e-6), 0)[:H0, :W0] * mask).astype("f4")


def robust_norm(x, lo=1.0, hi=99.0):
    v = x.astype("f8"); a, b = np.percentile(v, [lo, hi]); c = np.clip(v, a, b); mid = np.median(c); s = 1.4826 * np.median(np.abs(c - mid))
    if not np.isfinite(s) or s < 1e-6: s = max(np.sqrt(np.mean((v - v.mean()) ** 2)), 1e-6)
    return ((c - mid) / s).astype("f4")
