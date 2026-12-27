# onsheet.py PATCH_DIR... : how well a grown mesh follows the published sheet map.
# d: distance (voxels) from mesh points to the nearest sheet voxel; ang: angle between mesh normal and the CT sheet normal
import sys, json, numpy as np, tifffile
sys.path.insert(0,'/tmp/vc/repo/kit')
import importlib.util, zarr
from scipy import ndimage
def arr(url,l): return zarr.open_array(store=zarr.storage.FsspecStore.from_url(f"{url}/{l}",read_only=True),mode='r')
def frac(meshdir,cfg,n=400,seed=0,h=12):
    X,Y,Z=[tifffile.imread(f'{meshdir}/{c}.tif').astype(np.float64) for c in 'xyz']
    P=np.stack([X,Y,Z],-1); ok=(P>0).all(-1)
    du=np.gradient(P,axis=1); dv=np.gradient(P,axis=0); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9
    ok=ndimage.binary_erosion(ok,iterations=2)
    idx=np.argwhere(ok); rng=np.random.default_rng(seed); idx=idx[rng.choice(len(idx),min(n,len(idx)),replace=False)]
    s0=arr(cfg['surface'],0); out=[]
    import concurrent.futures as cf
    def one(ij):
        p=P[tuple(ij)]; c=np.round(p).astype(int)[::-1]
        lo=np.maximum(c-h,0); b=np.asarray(s0[lo[0]:c[0]+h+1,lo[1]:c[1]+h+1,lo[2]:c[2]+h+1])>0
        if b.shape!=(2*h+1,)*3: return None
        on=b[h-2:h+3,h-2:h+3,h-2:h+3].any()
        g=ndimage.gaussian_filter(b.astype(np.float32),2); G=np.stack(np.gradient(g))[:,3:-3,3:-3,3:-3].reshape(3,-1)
        w,v=np.linalg.eigh(G@G.T); nn=v[:,-1][::-1]           # dominant sheet normal, xyz
        coh=(w[2]-w[1])/(w.sum()+1e-9)
        return tuple(ij),bool(on),float(abs(nn@N[tuple(ij)])),float(coh)
    with cf.ThreadPoolExecutor(16) as ex: r=[x for x in ex.map(one,idx) if x]
    return P.shape[:2],r
if __name__=='__main__':
    for d in sys.argv[1:]:
        cfg=json.load(open(f'{d}/meta.json'))['config'] if len(d)<400 else None
        sh,r=frac(f'{d}/mesh',cfg)
        on=np.array([x[1] for x in r]); c=np.array([x[2] for x in r]); ang=np.degrees(np.arccos(np.clip(c,0,1)))
        print(d.split('sweeps/')[-1][:32], 'n',len(r),'on sheet %.2f'%on.mean(),'angle<20 %.2f'%(ang<20).mean(),'both %.2f'%((ang<20)&on).mean(),'median angle %.0f'%np.median(ang),flush=True)
