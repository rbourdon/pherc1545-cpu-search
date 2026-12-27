"""Crack test for marks an ink reader drew. mark.py MODEL STACK(z,r,c; index 30-d) INK_LOGITS.npy OUTNAME r0 r1 c0 c1 [r0 r1 c0 c1 ...]: mean crack score inside the strokes minus a ring round them, against the same stencil at other places, turns, mirrors and depths of the sheet"""
import sys,os,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"/tmp/vc/crack"); M,SF,IF,O=sys.argv[1:5]; B=list(map(int,sys.argv[5:])); sys.argv=["eval.py",M]; from eval import *
torch.set_num_threads(1); S=np.load(SF,mmap_mode="r"); mid=S.shape[0]//2; Zs=[z for z in range(mid-12,mid+13,2)] if S.shape[0]>=33 else list(range(mid-9,mid+10,3)); f=f"/tmp/vc/crack/mk_{O}_{M}.npy"
if not os.path.exists(f): np.save(f,np.stack([big(S,z) for z in Zs]))
V=np.load(f); sz=V.shape[:0:-1]; ok=((cv2.resize((np.asarray(S[mid])>30).astype("f4"),sz,interpolation=cv2.INTER_AREA)>.9)).astype("f4"); I=1/(1+np.exp(-np.load(IF).astype("f4"))); s=cv2.resize(I,sz,interpolation=cv2.INTER_AREA)
for b in range(0,len(B),4):
    a,b1,c,d=[x//4 for x in B[b:b+4]]; L=np.pad(s[a:b1,c:d],12); n=max(L.shape); L=np.pad(L,((0,n-L.shape[0]),(0,n-L.shape[1]))); ink=(L>.55).astype("f4"); ring=((cv2.dilate((L>.35).astype(np.uint8),np.ones((21,21),np.uint8))>0)&(cv2.dilate((L>.35).astype(np.uint8),np.ones((5,5),np.uint8))==0)).astype("f4")
    def stat(v,i,r):
        F=lambda q,t:cv2.filter2D(q,-1,t,anchor=(0,0),borderType=cv2.BORDER_CONSTANT); hi,hr=F(ok,i),F(ok,r); x=F(v*ok,i)/np.maximum(hi,1)-F(v*ok,r)/np.maximum(hr,1); x[(hi<.8*i.sum())|(hr<.6*r.sum())]=np.nan; return x
    rr,cc=a-12,c-12; h=n//2; J=V[:,max(0,rr):max(0,rr)+n,max(0,cc):max(0,cc)+n]; io=ink[max(0,-rr):,max(0,-cc):][:J.shape[1],:J.shape[2]]*ok[max(0,rr):max(0,rr)+n,max(0,cc):max(0,cc)+n]; ro=ring[max(0,-rr):,max(0,-cc):][:J.shape[1],:J.shape[2]]*ok[max(0,rr):max(0,rr)+n,max(0,cc):max(0,cc)+n]; ob=[float((v*io).sum()/io.sum()-(v*ro).sum()/ro.sum()) for v in J]; nul=[]
    for t in range(8):
        i,r=[np.rot90(m[:,::-1] if t>3 else m,t%4).copy() for m in(ink,ring)]; x=np.nanmax(np.stack([stat(V[j],i,r) for j in range(0,len(Zs),2 if len(Zs)>8 else 1)]),0); x[max(0,rr-h):rr+h+1,max(0,cc-h):cc+h+1]=np.nan; x=x[::6,::6]; nul.append(x[np.isfinite(x)])
    nul=np.concatenate(nul); print(M,O,B[b:b+4],{mid-z:round(o,3) for z,o in zip(Zs,ob)},"| other places mean %.3f sd %.3f max %.3f n %d share as high %.5f, z %.1f"%(nul.mean(),nul.std(),nul.max(),len(nul),(nul>=max(ob)).mean(),(max(ob)-nul.mean())/nul.std()),flush=True)
