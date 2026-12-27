"""voidtest.py STACK.npy SCAN_DIR DEPTH : does the ink reader light the thin skin over voids?
Void under skin = papyrus present in layers d-2..d+4 (mean > 90) and at least half of layers d-12..d-4 darker than 60.
Prints the share of that area the reader lights (ink > 0.6 at DEPTH) against the share it lights on papyrus with no void beneath."""
import sys, numpy as np
from PIL import Image
from scipy import ndimage
st = np.load(sys.argv[1], mmap_mode='r'); D = sys.argv[2]; d = int(sys.argv[3]); c = st.shape[0] // 2 + d
ink = np.asarray(Image.open(f'{D}/depth_{d:+03d}.png').convert('L')).astype(np.float32) / 255
skin = np.asarray(st[c - 2:c + 5]).astype(np.float32).mean(0)
under = (np.asarray(st[c - 12:c - 3]) < 60).mean(0)
above = (np.asarray(st[c + 5:c + 13]) < 60).mean(0)
on = (skin > 90) & (ink > 0.02)                       # papyrus on top, tile was read
vs = on & (ndimage.uniform_filter(under.astype(np.float32), 9) > 0.5)
plain = on & (ndimage.uniform_filter(under.astype(np.float32), 25) < 0.1)
lit = ink > 0.6
print(f'{D.split("/")[-1]} depth {d:+d}: papyrus read {on.mean():.3f} of frame; void under skin {vs.sum() / on.sum():.3f} of it')
print(f'  reader lights {lit[vs].mean():.3f} of void-under-skin, {lit[plain].mean():.3f} of papyrus with nothing beneath, {lit[on].mean():.3f} overall')
print(f'  of lit papyrus, {vs[lit & on].mean():.3f} is void-under-skin (chance {vs[on].mean():.3f})')
lab, n = ndimage.label(vs); sz = ndimage.sum(vs, lab, range(1, n + 1)); big = [i + 1 for i in np.argsort(sz)[::-1][:400] if sz[i] > 600]
fr = ndimage.mean(lit, lab, big); print(f'  {len(big)} void patches over 600 px: reader lights more than half of {int((np.array(fr) > .5).sum())}, under a tenth of {int((np.array(fr) < .1).sum())}')
np.save(f'/tmp/vc/sw3/cf/vs_{D.split("/")[-1]}_{d:+03d}.npy', vs)
if len(sys.argv) > 4:
    r0, r1, c0, c1 = map(int, sys.argv[4:8]); b = (slice(r0, r1), slice(c0, c1))
    print(f'  box {r0}:{r1},{c0}:{c1}: lit {lit[b].mean():.3f}; of lit, void-under-skin {vs[b][lit[b]].mean():.3f}; void share of box {vs[b].mean():.3f}')
