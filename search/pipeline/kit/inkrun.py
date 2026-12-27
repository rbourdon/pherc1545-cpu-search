"""CPU ink inference for villa hybrid 3D-2D ink checkpoints (ink_9um, reader-v3/v4, argus-v3).

Input: a surface volume .npy of shape (layers, H, W) uint8, surface in the middle layer, or a remote
surface-volume zarr URL. Output: one PNG per direction (white = ink) plus a JSON line of timings.
Checkpoints are loaded with torch.load(weights_only=True): no pickled code runs.
"""
import sys, os, types, time, json, argparse
import numpy as np, torch

VILLA = os.environ.get("VILLA_SRC", "/tmp/vc/villa/vesuvius/src")
pkg = types.ModuleType("vesuvius"); pkg.__path__ = [VILLA + "/vesuvius"]; sys.modules["vesuvius"] = pkg
vr = types.ModuleType("vc_reader"); vr.__path__ = []; sys.modules["vc_reader"] = vr
for name in ("transforms", "images", "reader"):
    m = types.ModuleType("vc_reader." + name); sys.modules["vc_reader." + name] = m; setattr(vr, name, m)
sys.modules["vc_reader.reader"].ZarrWriter = object
sys.path.insert(0, VILLA)
from vesuvius.ink_detection.models.checkpoint import select_inference_weights, config_from_checkpoint  # noqa: E402
from vesuvius.ink_detection.models.model import make_model  # noqa: E402


# INK_BF16=1 halves inference time on CPUs with AMX/AVX512-BF16; output matches float32 to r > 0.999.
BF16 = os.environ.get("INK_BF16", "0") == "1"


def robust_norm(x, lo=1.0, hi=99.0):
    v = x.astype(np.float64)
    a, b = np.percentile(v, [lo, hi])
    c = np.clip(v, a, b); center = np.median(c)
    scale = 1.4826 * np.median(np.abs(c - center))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = max(np.sqrt(np.mean((v - v.mean()) ** 2)), 1e-6)
    return ((c - center) / scale).astype(np.float32)


def build(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    loss = ck["config"].get("loss")
    if isinstance(loss, dict) and isinstance(loss.get("terms"), list):
        # Inference ignores the loss; keep only terms this villa checkout knows (reader-v4 trained with BrierNNPULoss).
        kept = [t for t in loss["terms"] if t.get("name") == "LabelSmoothedDCAndBCELoss"]
        loss["terms"] = kept or [{"name": "LabelSmoothedDCAndBCELoss", "weight": 1.0}]
    cfg = config_from_checkpoint(ck)
    model = make_model(cfg)
    _, sd = select_inference_weights(ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    ps = ck["config"].get("patch_size", [17, 128, 128])
    return model, int(ps[0]), int(ps[1])


def run(vol, model, D, P, stride, batch=4):
    H, W = vol.shape[1:]
    acc = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    ys = list(range(0, max(H - P, 0) + 1, stride)); xs = list(range(0, max(W - P, 0) + 1, stride))
    if ys[-1] != max(H - P, 0): ys.append(max(H - P, 0))
    if xs[-1] != max(W - P, 0): xs.append(max(W - P, 0))
    w = np.outer(np.hanning(P + 2)[1:-1], np.hanning(P + 2)[1:-1]).astype(np.float32)
    n = 0; B, pos = [], []
    def flush():
        x = torch.from_numpy(np.stack(B))[:, None]
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=BF16):
            y = model(x)
        if isinstance(y, dict): y = y.get("ink", next(iter(y.values())))
        if isinstance(y, (list, tuple)): y = y[0]
        p = torch.sigmoid(y.float())[:, 0].numpy()
        for (yy, xx), pp in zip(pos, p):
            h, ww = min(P, H - yy), min(P, W - xx)
            acc[yy:yy + h, xx:xx + ww] += pp[:h, :ww] * w[:h, :ww]; cnt[yy:yy + h, xx:xx + ww] += w[:h, :ww]
        B.clear(); pos.clear()
    for yy in ys:
        for xx in xs:
            crop = vol[:, yy:yy + P, xx:xx + P]
            if crop.shape[1] < P or crop.shape[2] < P:
                crop = np.pad(crop, ((0, 0), (0, P - crop.shape[1]), (0, P - crop.shape[2])))
            if (crop > 0).mean() < 0.3: continue
            B.append(robust_norm(crop)); pos.append((yy, xx)); n += 1
            if len(B) == batch: flush()
    if B: flush()
    pred = np.where(cnt > 1e-3, acc / np.maximum(cnt, 1e-6), 0)
    return pred, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("volume"); ap.add_argument("ckpt"); ap.add_argument("outprefix")
    ap.add_argument("--direction", choices=["forward", "reverse", "both"], default="both")
    ap.add_argument("--roi", type=int, nargs=4)  # r0 r1 c0 c1
    ap.add_argument("--stride-frac", type=float, default=0.5)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
    if a.volume.endswith(".npy"):
        arr = np.load(a.volume, mmap_mode="r")
    else:
        import zarr
        arr = zarr.open_array(store=zarr.storage.FsspecStore.from_url(a.volume.rstrip("/") + "/0", read_only=True), mode="r")
    if a.roi:
        r0, r1, c0, c1 = a.roi; vol = np.asarray(arr[:, r0:r1, c0:c1])
    else:
        vol = np.asarray(arr[:])
    model, D, P = build(a.ckpt)
    L = vol.shape[0]
    idx = np.arange(L); start = L // 2 - D // 2
    idx = idx[start:start + D] if L > D else idx
    dirs = ["forward", "reverse"] if a.direction == "both" else [a.direction]
    from PIL import Image
    res = {"ckpt": os.path.basename(a.ckpt), "patch": P, "shape": list(vol.shape), "bf16": BF16}
    for d in dirs:
        v = vol[idx[::-1]] if d == "reverse" else vol[idx]
        t = time.time(); pred, n = run(np.ascontiguousarray(v), model, D, P, max(1, int(P * a.stride_frac)))
        res[d] = {"patches": n, "seconds": round(time.time() - t, 1)}
        Image.fromarray((pred * 255).clip(0, 255).astype(np.uint8)).save(f"{a.outprefix}_{d}.png")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
