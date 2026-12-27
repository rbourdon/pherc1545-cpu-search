import numpy as np
def _q(cs,n,q):
    h=(n-1)*q; a=int(np.floor(h)); b=min(a+1,n-1); va,vb=np.searchsorted(cs,a,side="right"),np.searchsorted(cs,b,side="right"); return va+(vb-va)*(h-a)
def robust_norm(x,lo=1.,hi=99.):
    """inkrun.robust_norm for uint8 tiles through a histogram: same numbers"""
    assert x.dtype==np.uint8; n=x.size; c=np.bincount(x.ravel(),minlength=256); cs=np.cumsum(c); a,b=_q(cs,n,lo/100),_q(cs,n,hi/100); v=np.clip(np.arange(256.),a,b); ce=float(np.clip(_q(cs,n,.5),a,b))
    d=np.abs(v-ce); o=np.argsort(d,kind="stable"); ds=np.cumsum(c[o]); m=lambda k:d[o[np.searchsorted(ds,k,side="right")]]; med=(m((n-1)//2)+m(n//2))/2; s=1.4826*med
    if not np.isfinite(s) or s<1e-6: vm=(c*np.arange(256.)).sum()/n; s=max(np.sqrt((c*(np.arange(256.)-vm)**2).sum()/n),1e-6)
    return ((v-ce)/s).astype(np.float32)[x]
if __name__=="__main__":
    import sys,time; sys.path[:0]=["/tmp/vc/repo/kit"]; import inkrun
    S=np.load(sys.argv[1],mmap_mode="r"); r=np.random.default_rng(0); D=0; t1=t2=0
    for i in range(12):
        k,y,z=r.integers(0,100),r.integers(0,2180),r.integers(0,2180); x=np.ascontiguousarray(S[k:k+17,y:y+256,z:z+256]); t=time.process_time(); A=inkrun.robust_norm(x); t1+=time.process_time()-t; t=time.process_time(); B=robust_norm(x); t2+=time.process_time()-t; D=max(D,float(abs(A-B).max()))
    print("max diff",D,"old s",t1/12,"new s",t2/12)
