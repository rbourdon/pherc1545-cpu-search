# slide the letter net over a whole picture; keep local winners; count letters against their mirror-image twins. lscan.py CK PICTURE.npy(0..1, -1 outside) OUT [zooms]
import sys; sys.path.insert(0,'/tmp/s/sr'); from ltrain import *; import torch
def scan(m,p,zs=(.87,1.,1.15),st=4):
    H,W=p.shape; ok=cv2.erode((p>=0).astype('u1'),np.ones((25,25)))>0; q=np.clip(p,0,1).astype('f4'); ys=np.arange(20,H-20,st); xs=np.arange(20,W-20,st); acc=np.zeros((len(ys),len(xs),NC),'f4'); pts_=[(i,j) for i in range(len(ys)) for j in range(len(xs)) if ok[ys[i],xs[j]]]
    for z in zs:
        r=cv2.resize(q,None,fx=z,fy=z,interpolation=cv2.INTER_AREA if z<1 else cv2.INTER_LINEAR); r=np.pad(r,40)
        for a in range(0,len(pts_),512):
            b=pts_[a:a+512]; X=np.stack([r[int(ys[i]*z)+4:int(ys[i]*z)+76,int(xs[j]*z)+4:int(xs[j]*z)+76] for i,j in b])[:,None]
            with torch.inference_mode(), torch.autocast('cpu',dtype=torch.bfloat16): o=m(torch.from_numpy(X).to(memory_format=torch.channels_last)).float().softmax(1).numpy()
            for (i,j),v in zip(b,o): acc[i,j]+=v/len(zs)
    return ys,xs,acc
def peaks(ys,xs,acc,thr=.25,rad=26):
    s=acc[...,:-1].copy(); s=np.stack([cv2.blur(s[...,c],(3,3)) for c in range(s.shape[2])],-1); L=[]; tot=1-acc[...,-1]
    while True:
        k=np.unravel_index(s.argmax(),s.shape); v=s[k]
        if v<thr: break
        L.append((float(v),CL[k[2]],int(ys[k[0]]),int(xs[k[1]]))); yy,xx=np.ogrid[:len(ys),:len(xs)]; s[(abs(ys[yy]-ys[k[0]])<rad)&(abs(xs[xx]-xs[k[1]])<rad*.8)]=0
    return L
if __name__=='__main__':
    from ltest import load; torch.set_num_threads(4); m=load(sys.argv[1]).to(memory_format=torch.channels_last); p=np.load(sys.argv[2]); t=time.time(); ys,xs,a=scan(m,p); np.savez(sys.argv[3],ys=ys,xs=xs,acc=a.astype('f2')); L=peaks(ys,xs,a); print('%.0f s'%(time.time()-t),len(L),'peaks'); T={c[1:] for c in CL if c[0]=='~'}
    for lo,hi in ((.8,1.01),(.6,.8),(.45,.6),(.35,.45),(.25,.35)): q=[l for l in L if lo<=l[0]<hi]; print('%.2f-%.2f letters with a twin %d, twins %d, letters without %d'%(lo,hi,sum(l[1] in T for l in q),sum(l[1][0]=='~' for l in q),sum(l[1] not in T and l[1][0]!='~' for l in q)))
