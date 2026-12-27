# halves and truth by frequency for half-voxel cubes. cmp.py SHARP.npz cube.npy ...
import sys,numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares
d=np.load(sys.argv[1]); H=d['H'].astype('f4'); Ai,t,lo,c=d['Ai'],d['t'],d['lo'],d['c'].astype(float); Hf=nd.spline_filter(H,3,output=np.float32); Hs=nd.gaussian_filter(H,1.9)
def pos(p,zyx):  # zyx offsets (old voxels) from the centre, adjusted by the small affine p -> index in the sharp cube
    A=np.eye(3)+p[3:].reshape(3,3); y=np.tensordot(A,zyx,1)+p[:3].reshape((3,)+(1,)*(zyx.ndim-1)); x=y[::-1]+(c-t).reshape((3,)+(1,)*(zyx.ndim-1)); q=np.tensordot(Ai,x,1)-lo.reshape((3,)+(1,)*(zyx.ndim-1)); return q[::-1]
S=lambda V,p,z,o=1:nd.map_coordinates(V,pos(p,z),order=o,mode='nearest',prefilter=False)
ncc=lambda a,b:((a-a.mean())*(b-b.mean())).mean()/a.std()/b.std()
def grid(n,h): g=(np.arange(n)-(n-1)/2)*h; return np.stack(np.meshgrid(g,g,g,indexing='ij'))
P=None
for f in sys.argv[2:]:
    v=np.load(f); a=v.sum(0); n=a.shape[0]; h=.5; g=grid(n,h)
    if P is None:
        R=nd.gaussian_filter(a,1.2); bp=lambda q,s:q-nd.gaussian_filter(q,s); A0=S(Hs,np.zeros(12),g[:,::2,::2,::2]); B0=R[::2,::2,::2]
        cc=np.fft.ifftn(np.fft.fftn(bp(A0,6))*np.conj(np.fft.fftn(bp(B0,6)))).real; k=np.array(np.unravel_index(cc.argmax(),cc.shape)); m=len(B0); k=(k+m//2)%m-m//2; p=np.zeros(12); p[:3]=k; print('coarse shift',k)
        w=slice(8,n-8,4); sub=g[:,w,w,w]; T=R[w,w,w]; T=(T-T.mean())/T.std(); sc=np.r_[np.ones(3),np.full(9,1/50)]
        def fun(q): x=S(Hs,q*sc,sub); return ((x-x.mean())/x.std()-T).ravel()
        r=least_squares(fun,p/sc,max_nfev=25,diff_step=.02,x_scale=1.); P=r.x*sc; print('shift',P[:3].round(2),'affine/1000',(P[3:]*1000).round(1),'ncc',ncc(S(Hs,P,g),R).round(3))
        u=2; G=grid(n*u,h/u)+(0.); G=G-(G[:,0,0,0]-g[:,0,0,0]).reshape(3,1,1,1); full=np.stack([S(Hf,P,G[:,z],3) for z in range(n*u)]); F=np.fft.fftn(full); i=np.r_[0:n//2,n*u-n//2:n*u]; ideal=np.fft.ifftn(F[np.ix_(i,i,i)]).real/u**3
    w=np.hanning(n); W=w[:,None,None]*w[None,:,None]*w[None,None,:]; fq=np.fft.fftfreq(n)/h; qz=abs(fq)[:,None,None]; qr=np.sqrt(fq[:,None]**2+fq**2)[None]
    ft=lambda x:np.fft.fftn((x-x.mean())*W); X,Y,Z=ft(v[0]),ft(v[1]),ft(ideal); print(f)
    for nm,sel in (('in-plane (|kz|<.1)',(qz<.1)&(qr<1)),('all directions',None)):
        q=np.broadcast_to(qr,X.shape) if sel is not None else np.sqrt(qr**2+qz**2); b=np.minimum((q/.05).astype(int),19); m=np.broadcast_to(sel,X.shape) if sel is not None else np.ones(X.shape,bool)
        B=lambda z:np.bincount(b[m],z[m],minlength=20); C=lambda x,y:B((x*np.conj(y)).real)/np.sqrt(B(abs(x)**2)*B(abs(y)**2))
        print(' ',nm); print('   freq  ',' '.join('%5.3f'%((k+.5)*.05) for k in range(19))); print('   halves',' '.join('%5.2f'%x for x in C(X,Y)[:19])); print('   truth ',' '.join('%5.2f'%x for x in C(X+Y,Z)[:19])); pw=B(abs(X+Y)**2)/B(np.ones(X.shape)); print('   log2 power',' '.join('%5.1f'%x for x in np.log2(pw/pw[0])[:19]))
