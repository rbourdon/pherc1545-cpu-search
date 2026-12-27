"""Same output as kit/render_seg.py (tifxyz mesh to a layered surface volume), much faster: the sampling is in C and chunks stay in memory.

render(mesh, url, out_npy, layers, up, workers): mesh = folder with x/y/z.tif, url = uncompressed uint8 OME-Zarr with 128^3 chunks.
Reads level 0 with mesh coordinates in level-0 voxels only. Needs gcc; about 2 GB of memory for a 2.1 x 2.1 cm mesh and 121 layers."""
import concurrent.futures as cf, ctypes, json, os, subprocess, tempfile, time, urllib.error, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); C = 128


def _lib():
    so = "/tmp/vc/trilin.so"
    if not os.path.exists(so):
        fd, t = tempfile.mkstemp(suffix=".so"); os.close(fd)
        subprocess.run(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC", f"{HERE}/trilin.c", "-o", t, "-lm"], check=True); os.replace(t, so)
    return ctypes.CDLL(so)


def _fetch(url, c):
    for t in range(5):
        try:
            b = urllib.request.urlopen(f"{url}/0/{c[0]}/{c[1]}/{c[2]}", timeout=60).read()
            return np.frombuffer(b, np.uint8) if len(b) == C ** 3 else None
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(2 * (t + 1))
        except Exception:
            time.sleep(2 * (t + 1))
    raise RuntimeError(f"chunk {c} could not be read")


def render(mesh, url, out, layers, up, workers=4):
    import cv2, tifffile
    t0 = time.time(); half = layers // 2; url = url.rstrip("/"); A = [tifffile.imread(f"{mesh}/{k}.tif") for k in "xyz"]
    ok = (A[0] > 0) & (A[1] > 0) & (A[2] > 0); H, W = A[0].shape[0] * up, A[0].shape[1] * up
    m = cv2.resize(ok.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST); m = np.ascontiguousarray(cv2.erode(m, np.ones((up * 2 + 1, up * 2 + 1), np.uint8)))
    P = np.stack([cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for a in A], -1)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; n[m == 0] = 0; n = np.ascontiguousarray(n.astype(np.float32))
    sh = json.load(urllib.request.urlopen(f"{url}/0/.zarray", timeout=60)); assert sh["chunks"] == [C] * 3 and sh["compressor"] is None and sh["dtype"] == "|u1", sh
    g = [-(-s // C) for s in sh["shape"]]; L = _lib(); p = lambda a: a.ctypes.data_as(ctypes.c_void_p); I = ctypes.c_int; J = ctypes.c_long
    tab = np.zeros(g, np.uint8); L.mark(p(P), p(n), p(m), J(H * W), I(half), p(tab), *map(J, g), I(workers)); need = np.argwhere(tab); t1 = time.time()
    data = np.empty((len(need), C, C, C), np.uint8); idx = np.full(g, -1, np.int32)
    def get(k):
        b = _fetch(url, need[k])
        if b is not None: data[k] = b.reshape(C, C, C); idx[tuple(need[k])] = k
    with cf.ThreadPoolExecutor(24) as ex: list(ex.map(get, range(len(need))))
    t2 = time.time(); v = np.zeros((2 * half + 1, H, W), np.uint8)
    L.sample(p(P), p(n), p(m), J(H), J(W), I(half), p(idx), p(data), *map(J, g), p(v), I(workers)); np.save(out + ".tmp.npy", v); os.replace(out + ".tmp.npy", out)
    print(f"fast render {v.shape}: {len(need)} chunks, set-up {t1 - t0:.0f} s, download {t2 - t1:.0f} s, sampling {time.time() - t2:.0f} s", flush=True)
