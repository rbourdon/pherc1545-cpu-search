"""Rank every finished patch by how letter-like its levelled reader-v4 map looks (LimeGS legibility proxy), written face
against back. Usage: python -I legib_rank.py   (about 2 minutes on one core for 56 patches, needs setup.sh done)

Only compare scores made this way with each other. Contrast stretching changes the score a lot: raw maps of real text
(PHerc0841) score 0.02-0.11, the same maps stretched and halved like upright_*.jpg score 0.14-0.39 (best of six angles).
It judges how the ink map looks, so it is not evidence of ink by itself."""
import sys,glob,json,os,numpy as np
from PIL import Image
sys.argv=['sweep.py']; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import sweep,torch; torch.set_num_threads(1); m=sweep.load_legib(); rows=[]
for d in sorted(glob.glob('/tmp/vc/repo/sweeps/PHerc*/s0*')):
    f=d+'/meta.json'
    if not os.path.exists(f): continue
    M=json.load(open(f)); s=M.get('side'); um=M['config']['um_per_px']*2
    if not s: 
        import side; s=side.side(M['config'],d+'/mesh') if os.path.exists(d+'/mesh/x.tif') else None
    if not s: continue
    r=[]
    for k in(s['written'],{'forward':'reverse','reverse':'forward'}[s['written']]):
        p=f'{d}/upright_reader-v4_{k}.jpg'
        if not os.path.exists(p): r=None; break
        a=np.asarray(Image.open(p).convert('L'))
        if s['mirrored']: a=a[:,::-1]
        v=[sweep.legibility(x.copy(),um,m) for x in(a,a[::-1,::-1])]; r.append(max([y[0]['score'] for y in v if y] or [0]))
    if r: rows.append((r[0],r[1],d.split('/')[-2],os.path.basename(d)[:4])); 
rows.sort(reverse=True); print('n',len(rows)); print('written  back'); [print(f'{a:.4f} {b:.4f} {k} {s}') for a,b,k,s in rows]
w=np.array([r[0] for r in rows]); b=np.array([r[1] for r in rows]); print('median written %.4f back %.4f, max %.4f %.4f'%(np.median(w),np.median(b),w.max(),b.max()))
