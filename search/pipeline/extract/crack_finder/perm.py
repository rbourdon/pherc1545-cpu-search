"""Is the crack finder's hit on the alpha/upsilon chance? Mean crack score inside the letter strokes minus a ring round them, against the same stencil at every other place, turn and mirror of the whole patch. perm.py MODEL"""
import sys,time; sys.path.insert(0,"/tmp/vc/crack"); M=sys.argv[1]; sys.argv=["eval.py",M]; from eval import *; import glob,os
torch.set_num_threads(1); D=glob.glob("/tmp/vc/spots/PHerc1545_s001_z11306_y3329_x2238_1210_1210_22.6")[0]; S=np.load(D+"/stack.npy",mmap_mode="r"); f=f"/tmp/vc/crack/whole_{M}.npy"
if not os.path.exists(f): np.save(f,np.stack([big(S,z) for z in(6,9,12,15,18,21,24)]))
V=np.load(f); ok=cv2.erode((cv2.resize((S[15]>30).astype("f4"),V.shape[:0:-1],interpolation=cv2.INTER_AREA)>.9).astype(np.uint8),np.ones((3,3))).astype("f4")
W="/tmp/vc/spots/PHerc1545_s001_z11306_y3329_x2238_755_1905_9/"; I=1/(1+np.exp(-np.load(W+"argus3_0_00_written.npy").astype("f4"))); s=cv2.resize(I,(350,350),interpolation=cv2.INTER_AREA)
# find where the small crop sits in the whole patch, from the grey values
g=np.load(W+"stack.npy",mmap_mode="r")[15].astype("f4"); G=S[15].astype("f4"); q=cv2.resize(g,(350,350),interpolation=cv2.INTER_AREA); Q=cv2.resize(G,V.shape[:0:-1],interpolation=cv2.INTER_AREA); best=max((cv2.matchTemplate(Q,q[60:260,40:240],cv2.TM_CCOEFF_NORMED),) ,key=lambda a:a.max()); r0,c0=np.unravel_index(best.argmax(),best.shape); r0-=60; c0-=40; print("crop sits at",r0*4,c0*4,"match",round(float(best.max()),3))
def test(name,box):
    a,b,c,d=box; L=s[a:b,c:d]; L=np.pad(L,12); n=max(L.shape); L=np.pad(L,((0,n-L.shape[0]),(0,n-L.shape[1]))); ink=(L>.6).astype("f4"); ring=((cv2.dilate((L>.35).astype(np.uint8),np.ones((21,21),np.uint8))>0)&(cv2.dilate((L>.35).astype(np.uint8),np.ones((5,5),np.uint8))==0)).astype("f4")
    def stat(v,i,r):
        f=lambda t:cv2.filter2D(v*ok,-1,t,anchor=(0,0),borderType=cv2.BORDER_CONSTANT); h=lambda t:cv2.filter2D(ok,-1,t,anchor=(0,0),borderType=cv2.BORDER_CONSTANT); hi,hr=h(i),h(r); x=f(i)/np.maximum(hi,1)-f(r)/np.maximum(hr,1); x[(hi<.85*i.sum())|(hr<.7*r.sum())]=np.nan; return x
    O=[]; N=[]
    for k in range(7):
        x=stat(V[k],ink,ring); rr,cc=r0+a-12,c0+c-12; O.append(float(np.nanmax(x[max(0,rr-2):rr+3,max(0,cc-2):cc+3])))
    k=int(np.argmax(O)); nul=[]
    for t in range(8):
        i,r=[np.rot90(m[:,::-1] if t>3 else m,t%4).copy() for m in(ink,ring)]; x=np.nanmax(np.stack([stat(V[j],i,r) for j in range(7)]),0)
        if t==0: x[max(0,rr-50):rr+51,max(0,cc-60):cc+61]=np.nan
        else: x[max(0,rr-50):rr+51,max(0,cc-60):cc+61]=np.nan
        x=x[::5,::5]; nul.append(x[np.isfinite(x)])
    nul=np.concatenate(nul); print(M,name,"depth",[-9,-6,-3,0,3,6,9],"score",np.round(O,3),"| other places: mean %.3f sd %.3f max %.3f, n %d, share as high %.5f"%(nul.mean(),nul.std(),nul.max(),len(nul),(nul>=max(O)).mean()),flush=True)
import warnings; warnings.filterwarnings("ignore")
test("alpha",(95,205,80,185)); test("upsilon",(110,205,185,275)); test("both",(95,205,80,275))
