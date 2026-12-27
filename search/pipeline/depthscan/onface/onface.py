#!/usr/bin/env python3
"""onface.py MESH_DIR NAME YSIGN [x0 x1 z0 z1]   (run with python -I)
Move a traced sheet exactly onto its written face, read ink and cracks there, and test every shape for cracks.
MESH_DIR: tifxyz (x.tif y.tif z.tif, 1 voxel units). YSIGN: +1 if the written side looks to larger y, -1 if to smaller y (it looks to the roll's middle, y about 4800 at z 15000; the alpha's and the pi's pages, x 1200 to 3700 z 9000 to 13500, need -1). Wrong sign: the letters turn up in ink.npz 'back'.
Pictures are seen from the written side: a mesh whose columns run the other way is flipped, so x can run from right to left.
Output in $WORK/NAME (default /tmp/onface/NAME): surf.npz, raw.npy (35 layers), ink.npz, cracks.npz, table.txt, picture.jpg, mesh/ (tifxyz of the moved sheet).
The move uses fibre direction only: the depth where the along-the-row fibre layer ends towards the written side. No ink, no cracks.
Env: QUICK=1 = first look, half the time. RAW=block.npy with RAW_O=z,y,x uses a raw block you already have; otherwise the chunks needed are fetched (SCROLL=PHerc1545)."""
import sys,os,json,time,subprocess; K0='/tmp/vc/repo/'
sys.path[:0]=['/tmp/vc/crack',K0+'depthscan',K0+'depthscan/fast',K0+'extract',K0+'kit']; sys.path.append('/tmp/vc/ovlib'); os.environ.setdefault('KIT',K0+'kit')
import numpy as np,tifffile as t,cv2; from scipy.ndimage import map_coordinates as mc,gaussian_filter as gf,distance_transform_edt as edt,label; from scipy.interpolate import RectBivariateSpline as S; from concurrent.futures import ThreadPoolExecutor as TP
D=list(range(-17,18)); Q_=bool(os.environ.get('QUICK')); KD=(-3,0,3); CD=KD if Q_ else (-6,-3,0,3,6); ID=(0,) if Q_ else KD   # QUICK=1: ink at the face only and cracks at three depths, half the time, for a first look
def norm(P,s=6):
    Q=np.stack([gf(P[...,k],s) for k in range(3)],-1); n=np.cross(np.gradient(Q,axis=0),np.gradient(Q,axis=1)); return (n/(np.linalg.norm(n,axis=-1,keepdims=True)+1e-9)).astype('f4')
def stack(V,O,P,N):
    q=lambda d: mc(V,[P[...,2]+d*N[...,2]-O[0],P[...,1]+d*N[...,1]-O[1],P[...,0]+d*N[...,0]-O[2]],order=1,mode='constant',output='u1')
    with TP(4) as p: return np.stack(list(p.map(q,D)))
def face(r,iters=((16,8),(9,5),(5,3),(3,2))):
    H=[];B=[]
    for a in r:
        a=a.astype('f4'); g=gf(a,1.2)-gf(a,8); gz,gx=np.gradient(g); w=a>45; u=gf(np.where(w,gz**2,0),7)[2::4,2::4]; v=gf(np.where(w,gx**2,0),7)[2::4,2::4]; H.append((u-v)/(u+v+8)); B.append(gf(a,5)[2::4,2::4])
    H=np.array(H);B=np.array(B);n=len(D);s=np.zeros_like(H); DD=np.array(D)
    for i in range(5,n-6): s[i]=H[i-4:i+1].mean(0)-H[i+1:i+6].mean(0)+(B[i-3:i+1].mean(0)-B[i+1:i+5].mean(0))/25
    dl=np.zeros(H.shape[1:])
    for sg,rg in iters:
        c=np.array([gf(q,sg) for q in s])-((DD[:,None,None]-dl[None])/(rg*1.2))**2*.5; c[:5]=c[n-6:]=-99; k=np.clip(np.argmax(c,0),1,n-2); y0,y1,y2=[np.take_along_axis(c,(k+j)[None],0)[0] for j in (-1,0,1)]; f=np.clip(.5*(y0-y2)/(y0-2*y1+y2-1e-6),-.5,.5); f=np.where(np.minimum(y0,y2)<-50,0,f); dl=gf(DD[k]+f,sg*.6)
    return dl
def part(W,job):
    import torch,inkrun,fastnorm; torch.set_num_threads(1); cv2.setNumThreads(1); r=np.load(W+'raw.npy',mmap_mode='r'); kind,d=job.split(':'); d=int(d)
    if kind=='k':
        from fast import load as cl,score; nets=[cl('syn1'),cl('near2')]; np.save(W+f'k{d}.npy',cv2.resize(np.mean(score(r,d+17,nets),0).astype('f4'),(r.shape[2],r.shape[1])).astype('f2')); return
    import openvino as ov; inkrun.robust_norm=fastnorm.robust_norm; net=ov.Core().compile_model('/tmp/vc/argus3_logits.xml','CPU',{'INFERENCE_NUM_THREADS':1,'NUM_STREAMS':1,'INFERENCE_PRECISION_HINT':'bf16','ENABLE_CPU_PINNING':False})
    a=np.asarray(r[17+d-8:17+d+9]); a=np.ascontiguousarray(a if kind=='b' else a[::-1]); np.save(W+f'{kind}{d}.npy',np.clip(inkrun.run(a,lambda x:torch.from_numpy(net(x.numpy())[0]).float(),17,256,128,1)[0],0,1).astype('f2'))
def main():
    md,name,ys=sys.argv[1],sys.argv[2],float(sys.argv[3]); box=[float(v) for v in sys.argv[4:8]]; W=os.environ.get('WORK','/tmp/onface')+'/'+name+'/'; os.makedirs(W,exist_ok=True); t0=time.time()
    a=np.stack([t.imread(f'{md}/{c}.tif').astype('f8') for c in 'xyz'],-1); val=a[...,2]>0; ok=val.copy()
    if box: ok&=(a[...,0]>box[0])&(a[...,0]<box[1])&(a[...,2]>box[2])&(a[...,2]<box[3])
    rr,cc=np.where(ok); s=np.s_[rr.min():rr.max()+1,cc.min():cc.max()+1]; a,ok,val=a[s],ok[s],val[s]; i=edt(~val,return_distances=False,return_indices=True); b=a[i[0],i[1]]
    st=[float(np.median(np.linalg.norm(np.diff(a,axis=k),axis=-1)[(ok[1:]&ok[:-1]) if k==0 else (ok[:,1:]&ok[:,:-1])])) for k in (0,1)]; H,Wd=int((a.shape[0]-1)*st[0]),int((a.shape[1]-1)*st[1]); r=np.linspace(0,a.shape[0]-1,H); c=np.linspace(0,a.shape[1]-1,Wd)
    P=np.stack([S(np.arange(a.shape[0]),np.arange(a.shape[1]),gf(b[...,k],.6 if st[0]>12 else 1.5),kx=3,ky=3)(r,c) for k in range(3)],-1).astype('f4'); m=mc(ok.astype('f4'),np.meshgrid(r,c,indexing='ij'),order=1)>.99; N=norm(P); g=np.sign(np.median(N[...,1][m]))*np.sign(ys)
    if g<0: P,m,N=P[:,::-1].copy(),m[:,::-1].copy(),-N[:,::-1]; print('columns flipped, so that the picture is seen from the written side',flush=True)   # down x right must point at the viewer, else letters come out mirrored
    if os.environ.get('RAW'): V=np.load(os.environ['RAW'],mmap_mode='r'); O=[int(v) for v in os.environ['RAW_O'].split(',')]
    else:
        import sheetgrow as G; cj=json.load(open(K0+'kit/scrolls.json'))[os.environ.get('SCROLL','PHerc1545')]; v=G.zarr_arr(cj['volume'],0); lo=P[m].min(0)-40; hi=P[m].max(0)+40; O=[int(lo[k])//128*128 for k in (2,1,0)]; E=[(int(hi[k])//128+1)*128 for k in (2,1,0)]; need=set()
        for d in (-34,-17,0,17,34): need|=set(map(tuple,np.unique((((P+d*N)[m][::5][:,[2,1,0]]-O)//128).astype(int),axis=0)))
        V=np.zeros([E[k]-O[k] for k in range(3)],'u1')
        def f(k): z,y,x=[int(q)*128 for q in k]; V[z:z+128,y:y+128,x:x+128]=v[O[0]+z:O[0]+z+128,O[1]+y:O[1]+y+128,O[2]+x:O[2]+x+128]
        with TP(12) as p: list(p.map(f,sorted(need)))
    dl=face(stack(V,O,P,N)); dz=mc(dl,np.meshgrid((np.arange(H)-2)/4,(np.arange(Wd)-2)/4,indexing='ij'),order=1,mode='nearest').astype('f4'); P=P+dz[...,None]*N; n1=norm(P,4); n1*=np.sign((n1*N).sum(-1).mean()); R=stack(V,O,P,n1); np.save(W+'raw.npy',R); np.savez(W+'surf.npz',P=P,N=n1,m=m,move=dz); del V,R; print(name,(H,Wd),'move 5 50 95 %:',np.percentile(dz[m],(5,50,95)).round(1),f'{time.time()-t0:.0f} s',flush=True)
    J=[f'k:{d}' for d in CD]+[f'b:{d}' for d in ID]+['f:0']; run=lambda j: subprocess.run([sys.executable,'-I',__file__,'--part',W,j],check=True,env={**os.environ,'OMP_NUM_THREADS':'1'})
    with TP(int(os.environ.get('JOBS','4'))) as p: list(p.map(run,J))
    K={d:np.load(W+f'k{d}.npy').astype('f4') for d in CD}; I=np.stack([np.load(W+f'b{d}.npy') for d in ID]); bk=np.load(W+'f0.npy').astype('f4'); np.savez(W+'ink.npz',written=I,back=bk.astype('f2')); np.savez(W+'cracks.npz',**{str(d):K[d].astype('f2') for d in CD}); [os.remove(W+j.replace(':','')+'.npy') for j in J]
    ink=I.astype('f4').max(0); off=(edt(ink<.35)>20)&m; base={d:float(K[d][off].mean()) for d in CD}; L,n=label((ink>.6)&m); ig=ink>.35; rng=np.random.default_rng(1); rows=[]; q=5
    for i in range(1,n+1):
        g=L==i; ar=g.sum()/107**2
        if ar<.7: continue
        rr,cc=np.where(g); r0,r1,c0,c1=rr.min(),rr.max(),cc.min(),cc.max(); G=g[r0:r1+1,c0:c1+1]; v={d:float(K[d][r0:r1+1,c0:c1+1][G].mean()/base[d]) for d in CD}; tot=[]; g5=G[::q,::q]
        for _ in range(15000):
            a0=rng.integers(0,H-G.shape[0]+1); b0=rng.integers(0,Wd-G.shape[1]+1); z=np.s_[a0:a0+G.shape[0]:q,b0:b0+G.shape[1]:q]; gg=g5[:,::-1] if rng.random()<.5 else g5
            if m[z][gg].mean()<.99 or ig[z][gg].mean()>.1: continue
            tot.append(max(K[d][z][gg].mean()/base[d] for d in KD))
            if len(tot)>=800: break
        x=max(v[d] for d in KD); p0=P[rr[len(rr)//2],int(np.median(cc[rr==rr[len(rr)//2]]))]; rows.append((p0[2],p0[0],f'x {p0[0]:.0f} y {p0[1]:.0f} z {p0[2]:.0f}  {ar:.1f} mm2  cracks '+' '.join(f'{d:+d}:{v[d]:.1f}' for d in CD)+(f'  beats {100*np.mean(np.array(tot)<x):.1f} % of {len(tot)}' if tot else '  no room to compare')+f'  back over .5 on {100*(bk[g]>.5).mean():.0f} %'))
    T='\n'.join(r[2] for r in sorted(rows)); open(W+'table.txt','w').write(T+'\n'); print(T)
    k=np.clip((np.max([K[d] for d in KD],0)-.14)/.45,0,1)[...,None]; pap=np.array([214,232,240],'f4'); ic=np.array([28,24,30],'f4'); al=np.clip((ink-.15)/.6,0,1)[...,None]; mm=m[...,None]; A=np.where(mm,pap*(1-al)+ic*al,250); b=pap*(1-al*.4)+ic*al*.4; B=np.where(mm,b*(1-k)+np.array([30,60,215],'f4')*k,250); f=min(1,1400/Wd); o=[]
    for im in (A,B):
        im=cv2.resize(np.uint8(im),None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
        for c in range(0,Wd,200): 
            if m[H//2,c]: cv2.putText(im,f'{P[H//2,c,0]:.0f}',(int(c*f),im.shape[0]-6),0,.42,(200,90,0),1)
        for r in range(0,H,150):
            w=np.where(m[r])[0]
            if len(w): cv2.putText(im,f'{P[r,w[len(w)//2],2]:.0f}',(2,int(r*f)+12),0,.42,(200,90,0),1)
        o.append(im)
    cv2.imwrite(W+'picture.jpg',np.hstack([o[0],np.zeros((o[0].shape[0],6,3),'u1'),o[1]]) if o[0].shape[0]>o[0].shape[1]*.7 else np.vstack([o[0],np.zeros((6,o[0].shape[1],3),'u1'),o[1]]),[1,88]); os.makedirs(W+'mesh',exist_ok=True); Q=P[::8,::8].copy(); mq=m[::8,::8]; Q[~mq]=-1
    for j,c in enumerate('xyz'): t.imwrite(W+f'mesh/{c}.tif',Q[...,j],compression='zlib')
    json.dump({'bbox':[[float(Q[...,j][mq].min()) for j in range(3)],[float(Q[...,j][mq].max()) for j in range(3)]],'format':'tifxyz','scale':[.125,.125],'type':'seg','uuid':name+'_on_face'},open(W+'mesh/meta.json','w')); print(f'{time.time()-t0:.0f} s, output in {W}')
if __name__=='__main__':
    if sys.argv[1]=='--part': part(sys.argv[2],sys.argv[3])
    else: main()
