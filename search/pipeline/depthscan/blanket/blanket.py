"""blanket.py: read every layer of a block of a rolled scroll, no tracing. Started by blanket.sh, see README.md.
steps: plan (depth range) > slope (which way the layers run) > levels (surfaces that follow them) > read (argus-v3 on both faces) > table"""
import sys, os, json, time, glob, numpy as np
VC = '/tmp/vc/repo'; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [VC + '/kit', VC + '/depthscan/fast', '/tmp/vc/crack']; sys.path.append('/tmp/vc/ovlib'); os.environ.setdefault('KIT', VC + '/kit')
from scipy.ndimage import gaussian_filter1d as g1, gaussian_filter as gf, map_coordinates as mc
KEY = os.environ.get('SCROLL', 'PHerc1545'); STEP = float(os.environ.get('STEP', 6)); FACES = os.environ.get('FACES', 'bf'); STRIDE = int(os.environ.get('TILE_STEP', 192)); PX = json.load(open(VC + '/kit/scrolls.json'))[KEY]['um_per_px'] / 1000
W, A, B0, Z0, N = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(os.environ.get('SIZE', 1920))   # A = axis across the layers (y or x); B0 = start of the other one
P = W + '/plan.json'

def vol(l=0):
    import sheetgrow as G
    return G.zarr_arr(json.load(open(VC + '/kit/scrolls.json'))[KEY]['volume'], l)

def load(z0, z1, a0, a1, b0, b1, out=None, n=8):
    """block [z, across, along] as uint8"""
    from concurrent.futures import ThreadPoolExecutor
    v = vol(); s = (z1 - z0, a1 - a0, b1 - b0); o = np.zeros(s, 'u1') if out is None else np.lib.format.open_memmap(out, mode='w+', dtype='u1', shape=s); ma, mb = (v.shape[1], v.shape[2]) if A == 'y' else (v.shape[2], v.shape[1])
    def f(q):
        z, b = q; e, g = min(z // 128 * 128 + 128, z1, v.shape[0]), min(b // 256 * 256 + 256, b1, mb); a, c = max(a0, 0), min(a1, ma)
        if e <= z or g <= b or c <= a: return
        for t in range(4):
            try: r = v[z:e, a:c, b:g] if A == 'y' else np.asarray(v[z:e, b:g, a:c]).transpose(0, 2, 1); break
            except Exception:
                if t == 3: raise
                time.sleep(2 ** t)
        o[z - z0:e - z0, a - a0:c - a0, b - b0:g - b0] = r
    with ThreadPoolExecutor(n) as p: list(p.map(f, [(z, b) for z in sorted({z0} | set(range(z0 // 128 * 128 + 128, z1, 128))) for b in sorted({b0} | set(range(b0 // 256 * 256 + 256, b1, 256)))]))
    if out: o.flush()
    return o

def plan():
    v = vol(4); a = np.asarray(v[Z0 // 16:(Z0 + N) // 16]); a = a[:, :, B0 // 16:(B0 + N) // 16] if A == 'y' else a[:, B0 // 16:(B0 + N) // 16].transpose(0, 2, 1)
    s = (a > 78).mean((0, 2)); k = np.flatnonzero(s > .02)
    if len(k) < 6: print('no papyrus in this tile'); json.dump(dict(empty=True), open(P, 'w')); return
    y0, y1 = int(k[0]) * 16 - 48, int(k[-1]) * 16 + 64; d = os.environ.get('DEPTH'); y0, y1 = map(int, d.split(':')) if d else (y0, y1); y0 -= y0 % 8; y1 += -(y1 - y0) % 256; json.dump(dict(y0=y0, y1=y1, share=[round(float(x), 2) for x in s[k[0]:k[-1] + 1:8]]), open(P, 'w')); print('across the layers:', A, y0, 'to', y1)

def slope():
    p = json.load(open(P)); i, n = int(sys.argv[6]), int(sys.argv[7]); y0 = p['y0']; M = 40
    for y in range(y0 + 256 * i, p['y1'], 256 * n):
        f = f'{W}/slope/{y}.npy'
        if os.path.exists(f): continue
        t = time.time(); v = load(Z0, Z0 + N, y - M, y + 256 + M, B0, B0 + N, n=4); s = v.shape; d = np.zeros((s[0] // 4, s[1] // 2, s[2] // 4), 'f4')
        for q in range(4):
            for j in (0, 1):
                for k in range(4): d += v[q::4, j::2, k::4]
        del v; d /= 32; pap = d[1::2, 20:-20][:, 2::4, 1::2] > 70; np.clip(d, 20, 170, out=d); d = g1(d, .8, 1, truncate=3); g = [np.gradient(d, axis=k) * (.5 if k != 1 else 1) for k in range(3)]; del d; T = []
        for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            t_ = g[a] * g[b]; t_ = g1(t_, 4, 0, truncate=2.5)[::2]; t_ = g1(t_, 3.5, 1, truncate=2.5)[:, 20:-20][:, 2::4]; T.append(g1(t_, 4, 2, truncate=2.5)[:, :, ::2])
        zz, yy, xx, zy, zx, yx = T; w, e = np.linalg.eigh(np.stack([np.stack([zz, zy, zx], -1), np.stack([zy, yy, yx], -1), np.stack([zx, yx, xx], -1)], -2) + 1e-6 * np.eye(3)); m = e[..., 2]; m = m * np.sign(m[..., 1:2] + 1e-9); ny = np.maximum(m[..., 1], .3)
        np.save(f, np.stack([-m[..., 0] / ny, -m[..., 2] / ny, (w[..., 2] - w[..., 1]) / (w.sum(-1) + 1e-3), m[..., 1], pap[:, :zz.shape[1]].astype('f4')]).astype('f4')); print('slope', y, round(time.time() - t), 's', flush=True)

def surf():
    from scipy import sparse as sp; from scipy.sparse.linalg import cg
    p = json.load(open(P)); S = np.concatenate([np.load(f'{W}/slope/{y}.npy') for y in range(p['y0'], p['y1'], 256)], 2); y0 = p['y0'] + 4.5; c = (S[2] > .3) & (S[4] > 0); p['across'] = round(float((S[3][c] < .5).mean()), 3); json.dump(p, open(P, 'w')); print('share of neat papyrus standing the other way (needs the other axis):', p['across']); np.save(W + '/slope.npy', S[:3]); np.save(W + '/pap.npy', S[4] > 0)
    nz, ny, nx = S.shape[1:]; I = np.arange(nz * nx).reshape(nz, nx); R, C = np.mgrid[:nz, :nx]; pap = S[4]
    def D(a, b): n = a.size; r = np.arange(n); return sp.csr_matrix((np.r_[-np.ones(n), np.ones(n)], (np.r_[r, r], np.r_[a.ravel(), b.ravel()])), (n, nz * nx))
    Dx, Dz = D(I[:, :-1], I[:, 1:]), D(I[:-1], I[1:]); Sx, Sz = Dx.T.tocsr(), Dz.T.tocsr(); at = lambda k, h: mc(S[k], [R, (h - y0) / 8, C], order=1, mode='nearest')
    def solve(h, T, mu, it, tol=1e-3):
        for _ in range(it):
            q, s, c = at(0, h), at(1, h), np.clip(at(2, h), .02, 1) ** 2; wx = np.minimum(c[:, 1:], c[:, :-1]).ravel(); wz = np.minimum(c[1:], c[:-1]).ravel(); bx = (s[:, 1:] + s[:, :-1]).ravel() * 4; bz = (q[1:] + q[:-1]).ravel() * 4
            M = Sx @ sp.diags(wx) @ Dx + Sz @ sp.diags(wz) @ Dz + sp.diags(np.full(nz * nx, mu)); g, _ = cg(M, Sx @ (wx * bx) + Sz @ (wz * bz) + mu * T.ravel(), x0=h.ravel(), rtol=tol, maxiter=200, M=sp.diags(1 / M.diagonal())); h = .4 * h + .6 * g.reshape(nz, nx)
        return h
    good = lambda h: ((at(4, h) > .5) & (h > p['y0']) & (h < p['y1'])).mean()
    # first level: a flat plane where the layers are neatest, bent until it follows them; then outwards both ways
    co = (c * np.clip(S[2], 0, 1)).mean((0, 2)); co = np.convolve(co, np.ones(25) / 25, 'same'); m0 = y0 + 8 * int(co.argmax()); h = np.full((nz, nx), m0); t = time.time()
    for mu in (1 / 30 ** 2, 1 / 80 ** 2, 1 / 200 ** 2): h = solve(h, np.full((nz, nx), h.mean()) if mu > 1e-3 else h, mu, 8)
    print('first level at', round(m0), 'spans', np.percentile(h, (1, 50, 99)).round(), round(time.time() - t), 's', flush=True); out = {}
    for sg in (1, -1):
        H = [h]; dead = 0
        while dead < 3 and len(H) < 900:
            T = H[-1] + sg * STEP; n = solve(T, T, 1 / 14 ** 2, 2); d = gf(np.clip(sg * (n - H[-1]), STEP / 3, STEP * 1.7), 1.); d += STEP - d.mean() if abs(d.mean() - STEP) > 1 else 0; H.append(H[-1] + sg * np.clip(d, STEP / 3, STEP * 1.85)); dead = dead + 1 if good(H[-1]) < .02 else 0
        out[sg] = H[:len(H) - dead] if dead else H
    H = np.stack(out[-1][:0:-1] + out[1]).astype('f4'); np.save(W + '/H.npy', H); g = np.diff(H, axis=0); e = [np.abs(np.diff(H[k], axis=1) / 8 - (at(1, H[k])[:, 1:] + at(1, H[k])[:, :-1]) / 2)[(at(2, H[k])[:, 1:] > .3) & (at(4, H[k])[:, 1:] > .5)] for k in range(0, len(H), 25)]; e = np.concatenate(e)
    print(len(H), 'levels', round(time.time() - t), 's; step 1/50/99 %', np.percentile(g, [1, 50, 99]).round(1), '; slope error median', np.median(e).round(3), 'above .25:', (e > .25).mean().round(3), flush=True); os.makedirs(W + '/todo', exist_ok=True)

def mask(h, S, pap, y0):
    nz, nx = h.shape; Rr, Cc = np.mgrid[:nz, :nx]; a = [Rr, (h - y0 - 4.5) / 8, Cc]; q, s, c = [mc(np.asarray(S[i]), a, order=1, mode='nearest') for i in (0, 1, 2)]; pp = mc(pap.astype('f4'), a, order=1, mode='constant'); e = np.hypot(np.gradient(h, axis=1) / 8 - s, np.gradient(h, axis=0) / 8 - q); w = c > .15
    return (gf(np.where(w, np.minimum(e, 1), 1.), 3) < .28) & (gf(pp, 1) > .4)

def up(a, r0, r1, c0, c1): r, c = np.meshgrid((np.arange(r0, r1) - 1.5) / 8, (np.arange(c0, c1) - 1.5) / 8, indexing='ij'); return mc(a, [r, c], order=1, mode='nearest').astype('f4')

def stack(V, v0, h, D=range(-8, 9)):
    """17 layers along the normal of surface h, smaller depth first"""
    o = np.zeros((len(D), N, N), 'u1'); gx, gz = np.gradient(gf(h, 1), axis=1) / 8, np.gradient(gf(h, 1), axis=0) / 8; w = 160
    for r in range(0, N, w):
        for c in range(0, N, 480):
            r1, c1 = min(N, r + w), min(N, c + 480); y, p, q = [up(a, r, r1, c, c1) for a in (h, gx, gz)]; n = 1 / np.sqrt(1 + p * p + q * q); lo = max(0, int(y.min()) - v0 - 12); hi = min(V.shape[1], int(y.max()) - v0 + 14)
            if hi - lo < 4: continue
            za, zb, xa, xb = max(0, r - 12), min(N, r1 + 12), max(0, c - 12), min(N, c1 + 12); b = np.asarray(V[za:zb, lo:hi, xa:xb]); Z, X = np.mgrid[r:r1, c:c1].astype('f4')
            for i, d in enumerate(D): o[i, r:r1, c:c1] = mc(b, [Z - d * q * n - za, y + d * n - v0 - lo, X - d * p * n - xa], order=1, mode='constant')
    return o

class Keep:                                  # tiles with little papyrus are skipped
    def __init__(s, st, m): s.st, s.m, s.shape = st, m, st.shape
    def __getitem__(s, k): c = s.st[k]; return c if s.m[k[1:]].mean() > .25 else c * 0

def cores(q, f, M, st, k, h, nets, rng):
    """marks with 1 mm2 above .8, with the share on the other face and the crack rank among 200 random places"""
    import cv2
    n, L, s, ce = cv2.connectedComponentsWithStats((q > .8).astype('u1')); I = [i for i in range(1, n) if s[i, 4] * PX ** 2 >= 1]; R = []
    if not I: return R
    from fast import score
    C = np.mean(score(st, 8, nets), 0).astype('f4'); C = cv2.resize(C, (C.shape[1] * 4, C.shape[0] * 4)); C = np.pad(C, ((0, N - C.shape[0]), (0, N - C.shape[1]))); ink = q > .35; free = M & ~ink
    for i in I:
        x0, z0, w, hh, ar = s[i]; a = L[z0:z0 + hh, x0:x0 + w] == i; sl = np.s_[z0:z0 + hh, x0:x0 + w]; v = C[sl][a].mean(); b = []
        for t in range(1500):
            r, c = rng.integers(0, N - hh + 1), rng.integers(0, N - w + 1)
            if free[r + hh // 2, c + w // 2] and free[r:r + hh, c:c + w][a].mean() > .85: b.append(C[r:r + hh, c:c + w][a].mean())
            if len(b) == 200: break
        cx, cz = ce[i]; oo = np.asarray(f[sl][a]).mean() / max(q[sl][a].mean(), .01) if f is not None else -1
        R.append(dict(level=k, cx=int(cx), cz=int(cz), a=int(h[min(int(cz / 8), h.shape[0] - 1), min(int(cx / 8), h.shape[1] - 1)]), mm2=round(ar * PX ** 2, 2), w=round(w * PX, 1), h=round(hh * PX, 1), other=round(float(oo), 2), crack=round(100 * float(np.mean(np.array(b) < v))) if len(b) > 50 else -1, on=round(float(M[sl][a].mean()), 2)))
    return R

def fetch():
    """keeps the raw blocks that the readers need on disk, G levels at a time, two groups ahead"""
    p = json.load(open(P)); H = np.load(W + '/H.npy'); G = 12; K = len(H)
    for g in range(0, K, G):
        ks = range(g, min(K, g + G))
        if all(os.path.exists(f'{W}/ink/{k:04d}.json') for k in ks): continue
        while len(glob.glob(W + '/ct/*.ok')) >= 2:
            for f in glob.glob(W + '/ct/*.ok'):
                j = int(os.path.basename(f)[:-3])
                if all(os.path.exists(f'{W}/ink/{k:04d}.json') for k in range(j, min(K, j + G))): os.remove(f); os.remove(f[:-3] + '.npy'); os.remove(f[:-3] + '.json')
            time.sleep(1)
        h = H[g:g + G]; a0, a1 = int(h.min()) - 14, int(h.max()) + 16; a0, a1 = max(a0, p['y0'] - 40), min(a1, p['y1'] + 40); t = time.time(); load(Z0, Z0 + N, a0, a1, B0, B0 + N, W + f'/ct/{g}.npy'); json.dump(a0, open(W + f'/ct/{g}.json', 'w')); open(W + f'/ct/{g}.ok', 'w').close(); print('raw block for levels', g, 'to', ks[-1], 'depth', a0, a1, round(time.time() - t), 's', flush=True)

def read():
    import cv2, torch, inkrun, fastnorm, openvino as ov; from fast import load as cl
    torch.set_num_threads(1); cv2.setNumThreads(1); inkrun.robust_norm = fastnorm.robust_norm; nets = [cl('syn1'), cl('near2')]; net = ov.Core().compile_model('/tmp/vc/argus3_logits.xml', 'CPU', {'INFERENCE_NUM_THREADS': 1, 'NUM_STREAMS': 1, 'INFERENCE_PRECISION_HINT': 'bf16', 'ENABLE_CPU_PINNING': False}); go = lambda x: torch.from_numpy(net(x.numpy())[0]).float()
    y0 = json.load(open(P))['y0']; H = np.load(W + '/H.npy'); S = np.load(W + '/slope.npy', mmap_mode='r'); pap = np.load(W + '/pap.npy'); K = len(H); G = 12; rng = np.random.default_rng(int(sys.argv[6]))
    MID = os.environ.get('MIDAT')           # MIDAT=x,y: a place in the middle of the roll; more than 55 levels from it only the face that looks to the middle is read
    if MID: u, w = map(int, MID.split(',')); MID = int(np.abs(np.median(H[:, :, min(H.shape[2] - 1, max(0, (u - B0) // 8))], 1) - w).argmin()); print('middle of the roll at level', MID, flush=True)
    for k in range(K):
        fc = FACES if MID is None else FACES if abs(k - MID) <= 55 else 'b' if k < MID else 'f'
        if os.path.exists(f'{W}/ink/{k:04d}.json'): continue
        try: os.mkdir(f'{W}/todo/{k}')
        except FileExistsError: continue
        g = k // G * G
        while not os.path.exists(f'{W}/ct/{g}.ok'): time.sleep(.5)
        t = time.time(); m = mask(H[k], S, pap, y0); M = cv2.resize(m.astype('u1'), (N, N), interpolation=cv2.INTER_NEAREST) > 0; R = {'cm2': round(float(M.sum()) * PX ** 2 / 100, 2), 'b': [], 'f': []}
        if M.mean() > .01:
            st = stack(np.load(f'{W}/ct/{g}.npy', mmap_mode='r'), json.load(open(f'{W}/ct/{g}.json')), H[k]); Q = {}; M &= st[8] > 0
            for f in fc: Q[f] = np.clip(inkrun.run(Keep(np.ascontiguousarray(st if f == 'b' else st[::-1]), M), go, 17, 256, STRIDE, 1)[0], 0, 1) * M; cv2.imwrite(f'{W}/ink/{k:04d}{f}.png', (Q[f] * 255).astype('u1'))
            for f in fc: R[f] = cores(Q[f], Q.get('f' if f == 'b' else 'b'), M, st, k, H[k], nets, rng)
            if R['b'] or R['f']: cv2.imwrite(f'{W}/ink/{k:04d}.jpg', st[8], [1, 88])
        json.dump(R, open(f'{W}/ink/{k:04d}.tmp', 'w')); os.rename(f'{W}/ink/{k:04d}.tmp', f'{W}/ink/{k:04d}.json'); print('level', k, 'of', K, 'cm2', R['cm2'], 'marks', len(R['b']), len(R['f']), round(time.time() - t), 's', flush=True)

def table():
    import cv2; H = np.load(W + '/H.npy'); K = len(H); T = {k: json.load(open(f'{W}/ink/{k:04d}.json')) for k in range(K) if os.path.exists(f'{W}/ink/{k:04d}.json')}; name = os.path.basename(W); O = f'{HERE}/out/{name}'; os.makedirs(O, exist_ok=True); cm = sum(t['cm2'] for t in T.values()); hits = []
    def small(k, f, c={}):
        if (k, f) not in c:
            a = cv2.imread(f'{W}/ink/{k:04d}{f}.png', 0); c[k, f] = np.zeros((N // 4, N // 4), 'u1') if a is None else (cv2.resize(a, (N // 4, N // 4), interpolation=cv2.INTER_AREA) > 190).astype('u1')
        return c[k, f]
    for f in FACES:
        C = [dict(c, face=f) for k in T for c in T[k][f]]
        for c in C:             # on how many levels in a row does it hold (half its size, overlapping)?
            n, L = cv2.connectedComponents(small(c['level'], f)); r, q = min(c['cz'] // 4, N // 4 - 1), min(c['cx'] // 4, N // 4 - 1); w0 = np.s_[max(0, r - 12):r + 13, max(0, q - 12):q + 13]; l = np.bincount(L[w0].ravel())[1:]; c['mask'] = me = L == (l.argmax() + 1) if l.size and l.max() else np.zeros_like(L, bool); c['holds'] = 1; c['big'] = 0
            for sg in (1, -1):
                k, cur = c['level'] + sg, me
                while k in T:
                    n2, L2 = cv2.connectedComponents(small(k, f)); v = np.bincount(L2[cur], minlength=n2); v[0] = 0; j = int(v.argmax()); nw = L2 == j
                    if v[j] < .3 * cur.sum() or nw.sum() * 16 * PX ** 2 < .5: break
                    if abs(k - c['level']) == 1 and nw.sum() * 16 * PX ** 2 >= .95: c['big'] = 1
                    c['holds'] += 1; cur = nw; k += sg
        C = sorted([c for c in C if c['big']], key=lambda c: -c['mm2']); keep = []
        for c in C:             # one line per mark: its largest level
            if not any(abs(c['level'] - d['level']) <= max(3, d['holds']) and (c['mask'] & d['mask']).sum() > .25 * min(c['mask'].sum(), d['mask'].sum()) for d in keep): keep.append(c)
        hits += keep
    rows = []
    for f in FACES:
        for k in T:
            h = [c for c in hits if c['face'] == f and abs(c['level'] - k) <= 1]
            for c in h:
                g = [d for d in h if 0 <= (d['cz'] - c['cz']) * PX <= 2.5]
                if len(g) >= 3: rows.append((len(g), f, k, min(d['cz'] for d in g) + Z0, max(d['cz'] for d in g) + Z0, sorted(d['cx'] + B0 for d in g), {id(d) for d in g}))
    rows.sort(key=lambda r: -r[0]); R = []
    for r in rows:
        if not any(len(r[6] & s[6]) >= 2 for s in R): R.append(r)
    inrow = set().union(*[r[6] for r in R]) if R else set(); n = {A: 'a', ('x' if A == 'y' else 'y'): 'cx', 'z': 'cz'}
    pos = lambda c: {'a': c['a'], 'cx': c['cx'] + B0, 'cz': c['cz'] + Z0}
    hits.sort(key=lambda c: (id(c) not in inrow, -c['mm2']))
    with open(O + '/hits.csv', 'w') as o:
        o.write('x,y,z,level,face,core_mm2,width_mm,height_mm,levels_held,other_face_share,crack_percentile,on_papyrus,in_row\n')
        for c in hits: p = pos(c); o.write(','.join(str(v) for v in (p[n['x']], p[n['y']], p[n['z']], c['level'], 'smaller' if c['face'] == 'b' else 'larger', c['mm2'], c['w'], c['h'], c['holds'], c['other'], c['crack'], c['on'], int(id(c) in inrow))) + '\n')
    sm = dict(tile=name, scroll=KEY, levels=K, read=len(T), layer_cm2=round(cm), papyrus_cm2=round(cm * STEP / 15), hits=len(hits), hits_per_100_levels=round(100 * len(hits) / max(1, len(T)), 1), other_way=json.load(open(P)).get('across'), rows=[dict(marks=r[0], face='smaller' if r[1] == 'b' else 'larger', level=r[2], z=[r[3], r[4]], along=r[5]) for r in R]); json.dump(sm, open(O + '/summary.json', 'w'), indent=1); print(json.dumps(sm)[:3000])
    G = []
    for c in hits[:24]:
        q = 190; i, j = [int(np.clip(c[v], q, N - q)) for v in ('cz', 'cx')]; a = 255 - cv2.imread(f"{W}/ink/{c['level']:04d}{c['face']}.png", 0)[i - q:i + q, j - q:j + q]; b = cv2.imread(f"{W}/ink/{c['level']:04d}.jpg", 0); b = b[i - q:i + q, j - q:j + q] if b is not None else a * 0; t = np.hstack([a, b]); t = cv2.resize(t, (480, 240), interpolation=cv2.INTER_AREA); p = pos(c); cv2.putText(t, f"{p[n['x']]} {p[n['y']]} {p[n['z']]} L{c['level']}{c['face']} {'ROW' if id(c) in inrow else ''}", (4, 14), 0, .42, 0, 3); cv2.putText(t, f"{p[n['x']]} {p[n['y']]} {p[n['z']]} L{c['level']}{c['face']} {'ROW' if id(c) in inrow else ''}", (4, 14), 0, .42, 255, 1); t[-2:] = 0; G.append(t)
    while len(G) % 4: G.append(np.zeros((240, 480), 'u1'))
    if G: cv2.imwrite(O + '/top.jpg', np.vstack([np.hstack(G[i:i + 4]) for i in range(0, len(G), 4)]), [1, 85])

if __name__ == '__main__': {'plan': plan, 'slope': slope, 'levels': surf, 'fetch': fetch, 'read': read, 'table': table}[sys.argv[1]]()
