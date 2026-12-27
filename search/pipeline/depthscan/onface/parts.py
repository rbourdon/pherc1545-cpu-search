# parts.py DIR "name:c0,r0;c1,r1;..." ... : test parts (polygons cut out of the ink) of one on-face result against moved places free of ink
import sys,numpy as np,cv2; from scipy.ndimage import distance_transform_edt as edt
W=sys.argv[1]+'/'; K=np.load(W+'cracks.npz'); I=np.load(W+'ink.npz'); s=np.load(W+'surf.npz'); m=s['m']; P=s['P']; ink=I['written'].astype('f4').max(0); bk=I['back'].astype('f4'); ID=(-3,0,3); K={d:K[str(d)].astype('f4') for d in (-6,-3,0,3,6)}
off=(edt(ink<.35)>20)&m; base={d:float(K[d][off].mean()) for d in K}; ig=ink>.35; H,Wd=m.shape; q=4; rng=np.random.default_rng(1)
for a in sys.argv[2:]:
    n,pt=a.split(':'); pts=np.array([[int(v) for v in p.split(',')] for p in pt.split(';')]); g=np.zeros(m.shape,'u1'); cv2.fillPoly(g,[pts],1); g=(g>0)&(ink>.6)&m; rr,cc=np.where(g); r0,r1,c0,c1=rr.min(),rr.max(),cc.min(),cc.max(); G=g[r0:r1+1,c0:c1+1]; v={d:K[d][r0:r1+1,c0:c1+1][G].mean()/base[d] for d in K}; g5=G[::q,::q]; tot=[]
    for _ in range(30000):
        a0=rng.integers(0,H-G.shape[0]+1); b0=rng.integers(0,Wd-G.shape[1]+1); z=np.s_[a0:a0+G.shape[0]:q,b0:b0+G.shape[1]:q]; gg=g5[:,::-1] if rng.random()<.5 else g5
        if m[z][gg].mean()<.99 or ig[z][gg].mean()>.1: continue
        tot.append(max(K[d][z][gg].mean()/base[d] for d in ID))
        if len(tot)>=800: break
    x=max(v[d] for d in ID); p=P[int(rr.mean()),int(cc.mean())]; print(f'{n}: x {p[0]:.0f} y {p[1]:.0f} z {p[2]:.0f} {g.sum()/107**2:.1f} mm2 cracks '+' '.join(f'{d:+d}:{v[d]:.1f}' for d in v)+f' beats {100*np.mean(np.array(tot)<x) if tot else -1:.1f} % of {len(tot)} back {100*(bk[g]>.5).mean():.0f} %')
