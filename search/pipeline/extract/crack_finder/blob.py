"""blobs(V, ok, depths): letter-size crack areas over a sheet, best first: (mass, depth, row, col, height_mm, width_mm) in stack pixels. V: list of models' (depth,H/4,W/4) scores"""
import numpy as np,cv2; from scipy import ndimage as ndi
def zmap(Vs,ok,s=4.5):
    V=np.mean([v/v[:,ok].std() for v in Vs],0); w=np.maximum(cv2.GaussianBlur(ok.astype("f4"),(0,0),s),.3); B=np.stack([cv2.GaussianBlur((v*ok).astype("f4"),(0,0),s)/w*ok for v in V]); med=np.median(B[:,ok]); return (B-med)/(1.4826*np.median(abs(B[:,ok]-med)))
def blobs(Z,depths,t=5,um=9.362):
    L=[]
    for k,z in enumerate(Z):
        q,n=ndi.label(z>t)
        if n:
            mass=ndi.sum(z-t,q,range(1,n+1)); 
            for i,sl in enumerate(ndi.find_objects(q)): L.append((round(float(mass[i])),depths[k],int((sl[0].start+sl[0].stop)*2),int((sl[1].start+sl[1].stop)*2),round((sl[0].stop-sl[0].start)*4*um/1000,1),round((sl[1].stop-sl[1].start)*4*um/1000,1)))
    L.sort(reverse=True); K=[]                                    # one entry per place: drop weaker ones within 1.2 mm
    for l in L:
        if all(np.hypot(l[2]-k[2],l[3]-k[3])>130 for k in K): K.append(l)
    return K
def okmap(S,sz):
    m=S.shape[0]//2; return cv2.erode((cv2.resize((np.asarray(S[m])>30).astype("f4"),sz,interpolation=cv2.INTER_AREA)>.9).astype(np.uint8),np.ones((9,9)))>0
if __name__=="__main__":
    C="/tmp/vc/crack/"; S=np.load("/tmp/vc/spots/PHerc1545_s001_z11306_y3329_x2238_1210_1210_22.6/stack.npy",mmap_mode="r"); V=[np.load(C+f"whole_{m}.npy") for m in("syn1","near2")]; ok=okmap(S,V[0].shape[:0:-1]); D=[-9,-6,-3,0,3,6,9]; D=[-d for d in D]; Z=zmap(V,ok); B=blobs(Z,D)
    for b in B[:14]: print(b)
    R=[]
    for m,d,r,c,h,w in B[:8]:
        q=170; r0,c0=int(np.clip(r-q,0,S.shape[1]-2*q)),int(np.clip(c-q,0,S.shape[2]-2*q)); g=np.asarray(S[15-d-1:15-d+2,r0:r0+2*q,c0:c0+2*q]).astype("f4").mean(0); g-=cv2.GaussianBlur(g,(0,0),30); lo,hi=np.percentile(g,(1,99.6)); g=cv2.resize((np.clip((g-lo)/(hi-lo),0,1)*255).astype(np.uint8),(500,500),interpolation=cv2.INTER_CUBIC); z=Z[D.index(d)][r0//4:(r0+2*q)//4,c0//4:(c0+2*q)//4]; z=cv2.resize((np.clip(z/12,0,1)*255).astype(np.uint8),(500,500),interpolation=cv2.INTER_CUBIC); cv2.putText(g,f"{m} r{r} c{c} d{d:+d}",(6,22),0,.6,255,2); R.append(np.vstack([g,z]))
    cv2.imwrite(C+"blob_ay.jpg",np.vstack([np.hstack(R[:4]),np.hstack(R[4:])]),[1,88])
