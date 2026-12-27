"""shape.py OUTDIR KEY...  cross-sections of each scroll at pyramid level 4 (16x), to see which parts are flat slabs.
Writes OUTDIR/KEY.jpg (five cross-sections along z) and prints the scan size and the box of papyrus."""
import sys, os, json, numpy as np, cv2
VC = '/tmp/vc/repo'; sys.path[:0] = [VC + '/kit']; os.environ.setdefault('KIT', VC + '/kit')
import sheetgrow as G
S = json.load(open(VC + '/kit/scrolls.json')); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for key in sys.argv[2:]:
    try:
        v0 = G.zarr_arr(S[key]['volume'], 0); v = G.zarr_arr(S[key]['volume'], 4); nz = v.shape[0]; T = []; info = []
        for f in (.12, .3, .5, .7, .88):
            z = int(nz * f); a = np.asarray(v[z]); m = a > 78; r = np.flatnonzero(m.mean(1) > .02); c = np.flatnonzero(m.mean(0) > .02)
            info.append((z * 16, (int(r[0]) * 16, int(r[-1]) * 16) if r.size else None, (int(c[0]) * 16, int(c[-1]) * 16) if c.size else None, round(float(m.mean()), 3)))
            b = cv2.resize(a, (480, int(480 * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA); cv2.putText(b, f'z {z * 16}', (6, 18), 0, .55, 255, 2); T.append(b)
        h = max(t.shape[0] for t in T); T = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=0) for t in T]
        cv2.imwrite(f'{out}/{key}.jpg', np.hstack(T), [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(key, 'scan z y x', tuple(v0.shape), 'um', S[key]['um_per_px']); [print('   z', i[0], 'y', i[1], 'x', i[2], 'filled', i[3]) for i in info]
    except Exception as e: print(key, 'FAILED', repr(e)[:200])
    sys.stdout.flush()
