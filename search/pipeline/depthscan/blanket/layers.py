"""layers.py X Y Z [FACE] [AXIS]: what lies under a mark, layer by layer (826 thread). FACE = smaller (default) or larger, as in hits.csv. AXIS = y or x (the axis across the layers).
Loads 520 voxels round the place, follows the layer through it (no ink used), reads argus-v3 every 3 layers, and lists by depth, INSIDE the mark only: ink, cracks over blank, empty space, fibre direction.
WARNING: the fibre line is no test. On 9 likely letters and 8 other marks it does not tell the two apart (README). Judge by the picture.
Depth + = the side the writing looks to. Picture: /tmp/vc/blanket/hits/<x>_<y>_<z>.jpg. About 40 s on one core."""
import sys, os, json, numpy as np
VC = '/tmp/vc/repo'; sys.path[:0] = [VC + '/kit', VC + '/depthscan/fast', '/tmp/vc/crack']; sys.path.append('/tmp/vc/ovlib'); os.environ.setdefault('KIT', VC + '/kit')
import cv2, torch, sheetgrow as G, inkrun, fastnorm, openvino as ov
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates as mc, gaussian_filter as gf, label; from scipy import sparse as sp; from scipy.sparse.linalg import splu; from fast import load as cl, score
torch.set_num_threads(1); cv2.setNumThreads(1); inkrun.robust_norm = fastnorm.robust_norm
x, y, z = map(int, sys.argv[1:4]); face = sys.argv[4] if len(sys.argv) > 4 else 'smaller'; ax = sys.argv[5] if len(sys.argv) > 5 else 'y'; KEY = os.environ.get('SCROLL', 'PHerc1545'); R, Y = 260, 150; a, b = (y, x) if ax == 'y' else (x, y)
v = G.zarr_arr(json.load(open(VC + '/kit/scrolls.json'))[KEY]['volume'], 0); z0, a0, b0 = z - R, a - Y, b - R
def f(q): z1 = min(q + 128, z0 + 2 * R); return np.asarray(v[q:z1, a0:a0 + 2 * Y, b0:b0 + 2 * R] if ax == 'y' else v[q:z1, b0:b0 + 2 * R, a0:a0 + 2 * Y]).transpose((0, 1, 2) if ax == 'y' else (0, 2, 1))
with ThreadPoolExecutor(5) as p: V = np.concatenate(list(p.map(f, range(z0, z0 + 2 * R, 128))))
# follow the layer through the place
ST = 4; n = 2 * R // ST; B = V.astype('f4').reshape(n, ST, 2 * Y, n, ST).mean((1, 4)); I = np.arange(n * n).reshape(n, n); C0, C1 = np.mgrid[:n, :n]; dd = np.arange(-12, 13); w = np.exp(-.5 * (dd / 5.) ** 2)[:, None, None].astype('f4')
def D(p, q): k = p.size; r = np.arange(k); return sp.csr_matrix((np.r_[-np.ones(k), np.ones(k)], (np.r_[r, r], np.r_[p.ravel(), q.ravel()])), (k, n * n))
Dx, Dz = D(I[:, :-1], I[:, 1:]), D(I[:-1], I[1:]); h = np.full((n, n), float(Y)); m = np.hypot(C0 - n // 2, C1 - n // 2) < 4
for k in range(14):
    q = h[None] + dd[:, None, None]; i = np.clip(np.floor(q).astype(int), 0, 2 * Y - 2); t = (q - i).astype('f4'); u = gf(B[C0[None], i, C1[None]] * (1 - t) + B[C0[None], i + 1, C1[None]] * t, (1, .7, .7)); g0, g1_, g2 = np.gradient(u); s = (4, 4) if k < 5 else (1.6, 1.6); S = lambda e: gf((e * w).sum(0), s)
    aa, az, ab, zz, bb = S(g0 * g0), S(g1_ * g0), S(g2 * g0), S(g1_ * g1_), S(g2 * g2); p, q = (-az / (aa + 1e-3)).clip(-3, 3), (-ab / (aa + 1e-3)).clip(-3, 3); c = (((aa - zz - bb) / (aa + zz + bb + 1e-3)).clip(.02, 1) * aa / (aa + np.percentile(aa, 30))).clip(.01, 1)
    if k < 3: h = h + p[m].mean() * (C0 - n // 2) + q[m].mean() * (C1 - n // 2); h = h.clip(20, 2 * Y - 20); continue
    wx, wz = np.minimum(c[:, 1:], c[:, :-1]).ravel(), np.minimum(c[1:], c[:-1]).ravel(); M = Dx.T @ sp.diags(wx) @ Dx + Dz.T @ sp.diags(wz) @ Dz + sp.diags(np.where(m, 1., 1e-6).ravel()); r = Dx.T @ (wx * ((q[:, 1:] + q[:, :-1]) / 2).ravel()) + Dz.T @ (wz * ((p[1:] + p[:-1]) / 2).ravel()) + np.where(m, Y - h[m].mean(), 0).ravel()
    h = (h + .8 * splu(M.tocsc(), permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True)).solve(r).reshape(n, n).clip(-8, 8)).clip(28, 2 * Y - 28)
N = 2 * R; Z, X = np.mgrid[:N, :N].astype('f4'); up = lambda e: mc(e, [(Z - 1.5) / ST, (X - 1.5) / ST], order=1, mode='nearest').astype('f4'); hs = gf(h, 1); H, P, Q = up(h), up(np.gradient(hs, axis=1) / ST), up(np.gradient(hs, axis=0) / ST); nn = 1 / np.sqrt(1 + P * P + Q * Q); sg = 1 if face == 'smaller' else -1
L = {d: mc(V, [Z - sg * d * Q * nn, H + sg * d * nn, X - sg * d * P * nn], order=1, mode='constant') for d in range(-24, 25)}; st = np.stack([L[d] for d in range(-24, 25)])
net = ov.Core().compile_model('/tmp/vc/argus3_logits.xml', 'CPU', {'INFERENCE_NUM_THREADS': 1, 'NUM_STREAMS': 1, 'INFERENCE_PRECISION_HINT': 'bf16', 'ENABLE_CPU_PINNING': False}); go = lambda e: torch.from_numpy(net(e.numpy())[0]).float()
E = range(-9, 10, 3); A = {d: np.clip(inkrun.run(np.ascontiguousarray(st[16 + d:33 + d]), go, 17, 256, 132, 1)[0], 0, 1) for d in E}
def core(q):
    l, k = label(q > .5); s = l[R - 30:R + 31, R - 30:R + 31]; j = np.bincount(s.ravel(), minlength=k + 1); j[0] = 0; return l == j.argmax() if j.max() else q < -1
best = max(E, key=lambda d: (core(A[d]) * A[d]).sum()); M = core(A[best]); near = np.hypot(Z - R, X - R) < 200; M &= near
if M.sum() < 3000: print('no mark of half a mm2 at that place on this face'); sys.exit()
nets = [cl('syn1'), cl('near2')]; F = range(-12, 13, 3); K = {d: cv2.resize(np.mean(score(st, 24 + d, nets), 0).astype('f4'), (N, N)) for d in F}; ink = np.max([A[d] for d in E], 0) > .35; bl = ~ink & (st[24] > 0); lim = .62 * np.median(st[24][bl]); T = range(-18, 19, 3); W = {}
for d in T:
    e = np.mean([L[d + j].astype('f4') for j in (-1, 0, 1)], 0); o = gf(e, 1.2) - gf(e, 8); gz, gx = np.gradient(o); W[d] = (e < lim, gz ** 2, gx ** 2)
fib = lambda m, d: 100 * (W[d][1][m].mean() - W[d][2][m].mean()) / (W[d][1][m].mean() + W[d][2][m].mean())
kr = {d: K[d][M].mean() / max(K[d][bl].mean(), .01) for d in F}; fm = {d: fib(M, d) for d in T}; vo = {d: 100 * W[d][0][M].mean() for d in T}
print(f'mark at {x} {y} {z}, read from {face}: {M.sum() * (.009362) ** 2:.1f} mm2, best at depth {best:+d}'); print('depth          ', *[f'{d:+5d}' for d in T]); print('ink            ', *[f'{A[d][M].mean():5.2f}' if d in A else '    -' for d in T]); print('cracks/blank   ', *[f'{kr[d]:5.1f}' if d in kr else '    -' for d in T]); print('empty %        ', *[f'{vo[d]:5.0f}' for d in T]); print('fibres in mark ', *[f'{fm[d]:+5.0f}' for d in T]); print('fibres beside  ', *[f'{fib(bl & near, d):+5.0f}' for d in T], ' (+ = along the row, - = up and down)')
os.makedirs('/tmp/vc/blanket/hits', exist_ok=True); cs, _ = cv2.findContours(M.astype('u1'), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); O = [cv2.cvtColor((255 * (1 - A[best])).astype('u1'), cv2.COLOR_GRAY2BGR)]
for d in (-9, -6, -3, 0, 3, 6, 9):
    e = np.clip((np.mean([L[d + j].astype('f4') for j in (-1, 0, 1)], 0) - 20) * 1.35, 0, 255).astype('u1'); e = cv2.cvtColor(e, cv2.COLOR_GRAY2BGR); cv2.drawContours(e, cs, -1, (40, 40, 255), 1); cv2.putText(e, f'{d:+d}', (8, 30), 0, 1, (0, 255, 255), 2); O.append(e)
cv2.imwrite(f'/tmp/vc/blanket/hits/{x}_{y}_{z}.jpg', np.vstack([np.hstack(O[:4]), np.hstack(O[4:])])[:, :], [1, 90])
