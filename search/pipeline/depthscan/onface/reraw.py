# reraw.py NAME r0 r1 c0 c1 : fetch the raw layers of a window again and store them as NAME/win/raw.npy with cut ink, cracks, surf (for rawq.py)
import sys,json,os,numpy as np; sys.path[:0]=['/tmp/vc/repo/kit','/tmp/vc/repo/depthscan/onface']; os.environ.setdefault('KIT','/tmp/vc/repo/kit')
import onface as F,sheetgrow as G; from concurrent.futures import ThreadPoolExecutor as TP
W='/tmp/vc/sw/onface/'+sys.argv[1]+'/'; r0,r1,c0,c1=map(int,sys.argv[2:6]); q=np.s_[r0:r1,c0:c1]; s=np.load(W+'surf.npz'); P,N=s['P'][q],s['N'][q]; o=W+'win/'; os.makedirs(o,exist_ok=True)
v=G.zarr_arr(json.load(open('/tmp/vc/repo/kit/scrolls.json'))['PHerc1545']['volume'],0); f=P.reshape(-1,3); lo=f.min(0)-20; hi=f.max(0)+20; O=[int(lo[k])//128*128 for k in (2,1,0)]; E=[(int(hi[k])//128+1)*128 for k in (2,1,0)]
V=np.zeros([E[k]-O[k] for k in range(3)],'u1'); C=[(z,y,x) for z in range(0,V.shape[0],128) for y in range(0,V.shape[1],128) for x in range(0,V.shape[2],128)]
def g(k): z,y,x=k; V[z:z+128,y:y+128,x:x+128]=v[O[0]+z:O[0]+z+128,O[1]+y:O[1]+y+128,O[2]+x:O[2]+x+128]
with TP(12) as p: list(p.map(g,C))
np.save(o+'raw.npy',F.stack(V,O,P,N)); i=np.load(W+'ink.npz'); np.savez(o+'ink.npz',written=i['written'][:,r0:r1,c0:c1],back=i['back'][q]); k=np.load(W+'cracks.npz'); np.savez(o+'cracks.npz',**{a:k[a][q] for a in k.files}); np.savez(o+'surf.npz',P=P); print(o,P.shape,len(C),'chunks')
