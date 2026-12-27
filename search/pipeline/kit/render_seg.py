"""Render a tifxyz segment from a remote uncompressed OME-Zarr (128^3 uint8) into a layered surface volume."""
import sys, os, json, numpy as np, tifffile, urllib.request, concurrent.futures as cf, time
from scipy.ndimage import map_coordinates
import cv2
seg, url, out = sys.argv[1], sys.argv[2].rstrip('/'), sys.argv[3]
L = int(os.environ.get('LAYERS', 25)); half = L // 2
level = int(os.environ.get('LEVEL', 0)); cscale = float(os.environ.get('COORD_SCALE', 1.0))
cache = os.environ.get('CACHE', '/tmp/vc/ct800'); os.makedirs(cache, exist_ok=True)
X = tifffile.imread(seg + '/x.tif'); Y = tifffile.imread(seg + '/y.tif'); Z = tifffile.imread(seg + '/z.tif')
sc = json.load(open(seg + '/meta.json'))['scale'][0]; up = int(round(1 / sc))
valid = (X > 0) & (Y > 0) & (Z > 0)
H, W = X.shape[0] * up, X.shape[1] * up
def upz(a):
    return cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
x, y, z = upz(X) * cscale, upz(Y) * cscale, upz(Z) * cscale
m = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
m = cv2.erode(m.astype(np.uint8), np.ones((up * 2 + 1, up * 2 + 1), np.uint8)).astype(bool)
P = np.stack([x, y, z], -1)
du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0)
n = np.cross(du, dv); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
n[~m] = 0
# chunks needed
need = set()
for o in (-half - 1, 0, half + 1):
    q = P[m] + o * n[m]
    for c in np.unique((q[:, [2, 1, 0]] // 128).astype(np.int64), axis=0): need.add(tuple(c))
# also include neighbours along the path at intermediate offsets
for o in range(-half, half + 1, 4):
    q = P[m] + o * n[m]
    for c in np.unique((q[:, [2, 1, 0]] // 128).astype(np.int64), axis=0): need.add(tuple(c))
need = sorted(need); print('chunks', len(need), flush=True)
def fetch(c):
    f = f'{cache}/{c[0]}_{c[1]}_{c[2]}.npy'
    if os.path.exists(f): return 0
    for t in range(4):
        try:
            b = urllib.request.urlopen(f'{url}/{level}/{c[0]}/{c[1]}/{c[2]}', timeout=60).read()
            a = np.frombuffer(b, np.uint8)
            if a.size != 128 ** 3: a = np.zeros(128 ** 3, np.uint8)
            np.save(f + '.tmp.npy', a.reshape(128, 128, 128)); os.replace(f + '.tmp.npy', f); return len(b)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                np.save(f + '.tmp.npy', np.zeros((128, 128, 128), np.uint8)); os.replace(f + '.tmp.npy', f); return 0
        except Exception:
            time.sleep(2 * (t + 1))
    return -1
t = time.time()
with cf.ThreadPoolExecutor(32) as ex:
    got = list(ex.map(fetch, need))
print('fetched MB', sum(g for g in got if g > 0) / 1e6, 'failed', sum(g < 0 for g in got), f'{time.time()-t:.0f}s', flush=True)
outv = np.zeros((L, H, W), np.uint8)
T = 256
for r0 in range(0, H, T):
    for c0 in range(0, W, T):
        mm = m[r0:r0 + T, c0:c0 + T]
        if not mm.any(): continue
        p = P[r0:r0 + T, c0:c0 + T][mm]; nn = n[r0:r0 + T, c0:c0 + T][mm]
        pts = np.concatenate([p + o * nn for o in range(-half, half + 1)])
        lo = np.floor(pts.min(0)).astype(int) - 1; hi = np.ceil(pts.max(0)).astype(int) + 2
        lo = np.maximum(lo, 0)
        cz0, cy0, cx0 = lo[2] // 128, lo[1] // 128, lo[0] // 128
        cz1, cy1, cx1 = hi[2] // 128, hi[1] // 128, hi[0] // 128
        blk = np.zeros(((cz1 - cz0 + 1) * 128, (cy1 - cy0 + 1) * 128, (cx1 - cx0 + 1) * 128), np.uint8)
        for a in range(cz0, cz1 + 1):
            for b in range(cy0, cy1 + 1):
                for c in range(cx0, cx1 + 1):
                    f = f'{cache}/{a}_{b}_{c}.npy'
                    if os.path.exists(f):
                        blk[(a - cz0) * 128:(a - cz0 + 1) * 128, (b - cy0) * 128:(b - cy0 + 1) * 128, (c - cx0) * 128:(c - cx0 + 1) * 128] = np.load(f)
        coords = np.stack([pts[:, 2] - cz0 * 128, pts[:, 1] - cy0 * 128, pts[:, 0] - cx0 * 128])
        vals = map_coordinates(blk, coords, order=1, mode='constant', cval=0).reshape(L, -1)
        sub = outv[:, r0:r0 + T, c0:c0 + T]
        for k in range(L): sub[k][mm] = vals[k]
np.save(out, outv)
print('rendered', outv.shape, f'{time.time()-t:.0f}s')
