"""How much open air borders each face of a patch? Usage: python -I air.py PATCH_DIR...

The ink models can respond strongly on a face just because it opens onto air (PHerc0813 s001/s060/s061, 22 Dec: 51-58%
air beside the written face, 14% bright "ink" there and 1% on the back, and it turned out to be fibres). So before
trusting a big written/back contrast, check that both faces have similar air. Prints, per patch, the share of air voxels
8 to 14 voxels out on the written face and on the back, and the bright-ink share (reader-v4) on each.
Air = CT value under 75, which fits the 9.36 um 113 keV masked volumes. Takes about 10 s per patch."""
import sys,os,json,numpy as np,tifffile,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor as T
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
K=os.path.dirname(os.path.abspath(__file__)); SC=json.load(open(K+'/scrolls.json'))
def sample(url,P):   # nearest voxel at points P (…,3 xyz), 128^3 raw chunks
    q=np.round(P).astype(int); sh=q.shape[:-1]; q=q.reshape(-1,3)[:,::-1]; c=q//128; u,inv=np.unique(c,axis=0,return_inverse=True); out=np.zeros(len(q),np.uint8); order=np.argsort(inv.ravel(),kind='stable'); b=np.searchsorted(inv.ravel()[order],np.arange(len(u)+1))
    def f(i):
        for _ in range(3):
            try: a=np.frombuffer(urllib.request.urlopen(f"{url}/0/{'/'.join(map(str,u[i]))}",timeout=40).read(),np.uint8).reshape(128,128,128); break
            except urllib.error.HTTPError: return
            except Exception: a=None
        if a is None: return
        s=order[b[i]:b[i+1]]; r=q[s]%128; out[s]=a[r[:,0],r[:,1],r[:,2]]
    with T(16) as e: list(e.map(f,range(len(u))))
    return out.reshape(sh).astype(float)
def patch(d):
    key=d.split('/')[-2]; X,Y,Z=[tifffile.imread(f'{d}/mesh/{a}.tif').astype(float) for a in 'xyz']; ok=(X>0)&(Y>0)&(Z>0); P=np.stack([X,Y,Z],-1); Pn=P.copy(); Pn[~ok]=np.nan
    n=np.cross(np.gradient(Pn,axis=1),np.gradient(Pn,axis=0)); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; ok&=np.isfinite(n).all(-1)
    off=np.arange(-14,15,2); V=sample(SC[key]['volume'].rstrip('/'),P[ok][:,None]+off[None,:,None]*n[ok][:,None]); air=(V<75).astype(float); f=air[:,off>=8].mean(1); b=air[:,off<=-8].mean(1)
    A={}   # 'forward': beside the +normal face (the one the forward run reads), 'reverse': beside the -normal face
    for s,v in(('forward',f),('reverse',b)):
        g=np.full(X.shape,np.nan); g[ok]=v; A[s]=g
    I={s:np.asarray(Image.open(f'{d}/ink_reader-v4_{s}.png').convert('L').resize(X.shape[::-1],Image.BOX),float) for s in('forward','reverse')}
    return ok,A,I
if __name__=='__main__':
    for d in sys.argv[1:]:
        d=os.path.abspath(d); ok,A,I=patch(d); sd=json.load(open(d+'/meta.json')).get('side') if os.path.exists(d+'/meta.json') else None
        if not sd:
            sys.path.insert(0,K); import side; sd=side.side(SC[d.split('/')[-2]],d+'/mesh')
        w=sd['written']; b={'forward':'reverse','reverse':'forward'}[w]; br={s:100*(I[s][ok]>110).mean() for s in I}
        print(d.split('/')[-2],os.path.basename(d),f"air written {np.nanmean(A[w]):.2f} back {np.nanmean(A[b]):.2f} | bright % written {br[w]:.1f} back {br[b]:.1f}",flush=True)
