"""crk_places.py X0 Z0 run WORKER N TOP : argus-v3 on both faces in a 4.8 mm window round each of the TOP places of crackrank.pkl (CRACKS=1 ranking).  crk_places.py X0 Z0 draw I0 I1 OUT.jpg : the places again, ranked by cracks inside ink
Panels: raw layer with ink (yellow = smaller, blue = larger) and cracks (orange); the same bare; ink smaller; ink larger."""
import sys,os,json,pickle,glob,time; X0,Z0,MODE=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; SC=os.environ.get('SCROLL','PHerc1545'); W=f'/tmp/vc/blanket/{SC}_x{X0}_z{Z0}'; W+='_crk' if os.path.exists(W+'_crk') else ''; A=sys.argv; sys.argv=['x','read',W,'y',str(X0),str(Z0)]
sys.path.insert(0,"/tmp/vc/repo/depthscan/blanket"); import numpy as np,cv2; from scipy.ndimage import map_coordinates as mc,gaussian_filter as gf
S=256; P=pickle.load(open(W+'/crackrank.pkl','rb')); os.makedirs(W+'/pl',exist_ok=True)
if MODE=='run':
    import blanket as b,torch,inkrun,fastnorm,openvino as ov; torch.set_num_threads(1); cv2.setNumThreads(1); inkrun.robust_norm=fastnorm.robust_norm; net=ov.Core().compile_model('/tmp/vc/argus3_logits.xml','CPU',{'INFERENCE_NUM_THREADS':1,'NUM_STREAMS':1,'INFERENCE_PRECISION_HINT':'bf16','ENABLE_CPU_PINNING':False}); go=lambda x:torch.from_numpy(net(x.numpy())[0]).float()
    H=np.load(W+'/H.npy',mmap_mode='r'); w,n,top=int(A[4]),int(A[5]),int(A[6])
    for i in range(w,min(top,len(P)),n):
        k,x,z=P[i][1],P[i][2],P[i][4]; o=f'{W}/pl/{k:03d}_{x}_{z}.npz'
        if os.path.exists(o): continue
        t=time.time(); r0,c0=min(max(0,z-Z0-S),1920-2*S)//4*4,min(max(0,x-X0-S),1920-2*S)//4*4; h=gf(np.asarray(H[k]),1); y,p,q=[b.up(a,r0,r0+2*S,c0,c0+2*S) for a in (np.asarray(H[k]),np.gradient(h,axis=1)/8,np.gradient(h,axis=0)/8)]; nn=1/np.sqrt(1+p*p+q*q); ya,yb=int(y.min())-16,int(y.max())+18; V=b.load(Z0+r0-14,Z0+r0+2*S+14,ya,yb,X0+c0-14,X0+c0+2*S+14)
        c=np.load(f'{W}/crk/{k:03d}.npz')['c'][:,r0//4:r0//4+S//2,c0//4:c0//4+S//2]; j=int((c[:,S//4-40:S//4+40,S//4-40:S//4+40]>140).sum((1,2)).argmax()); R,C=np.mgrid[:2*S,:2*S].astype('f4'); st=np.stack([mc(V,[R+14-d*q*nn,y+d*nn-ya,C+14-d*p*nn],order=1,mode='constant') for d in range(j*3-8,j*3+9)]).astype('u1')
        I=[(np.clip(inkrun.run(np.ascontiguousarray(s),go,17,256,128,1)[0],0,1)*255).astype('u1') for s in (st,st[::-1])]; np.savez_compressed(o,st=st[4:13:2],c=c,b=I[0],f=I[1],j=j); print(i,P[i],round(time.time()-t),'s',flush=True)
else:
    L=[]
    for p in P:
        f=f'{W}/pl/{p[1]:03d}_{p[2]}_{p[4]}.npz'
        if not os.path.exists(f): continue
        q=np.load(f); c=cv2.resize(cv2.GaussianBlur(q['c'].max(0),(0,0),2),(2*S,2*S))>140; D=np.zeros((2*S,2*S),bool); D[S-150:S+150,S-150:S+150]=1; a=[float((c&D&(q[g]>115)).sum())*.009362**2 for g in 'bf']; L.append((max(a),a,p,f))
    L.sort(key=lambda t:-t[0]); T=[]
    for i,(s,a,p,_) in enumerate(L[:40]): print(i,f'{s:.2f} mm2 cracks in ink (smaller {a[0]:.2f}, larger {a[1]:.2f}) level {p[1]} x {p[2]} y {p[3]} z {p[4]}')
    for i in range(int(A[4]),min(int(A[5]),len(L))):
        s,a,p,f=L[i]; q=np.load(f); w=480; rs=lambda m,e=cv2.INTER_NEAREST:cv2.resize(m,(w,w),interpolation=e); I=[cv2.cvtColor(rs(cv2.createCLAHE(2,(4,4)).apply(q['st'][d]),cv2.INTER_CUBIC),8) for d in (2,3)]; J=I[0].copy()
        for m,col in ((q['c'].max(0)>140,(0,140,255)),(q['b']>115,(0,255,255)),(q['f']>115,(255,120,0))): cv2.drawContours(J,cv2.findContours(rs(m.astype('u1')),0,2)[0],-1,col,2)
        for u,v in (((255,)*3,4),((0,0,200),2)): cv2.putText(J,f'{i}: L{p[1]} {p[2]} {p[3]} {p[4]}',(5,20),0,.6,u,v)
        K=np.hstack([cv2.cvtColor(cv2.resize(255-q[g],(w//2,w//2),interpolation=cv2.INTER_AREA),8) for g in 'bf']); T.append(cv2.copyMakeBorder(np.vstack([J,I[0],K]),0,4,0,4,0,value=(255,)*3))
    while len(T)%4: T.append(T[0]*0)
    cv2.imwrite(A[6],np.vstack([np.hstack(T[i:i+4]) for i in range(0,len(T),4)]),[1,86])
