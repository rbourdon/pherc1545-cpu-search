"""Letter-size crack areas over whole patches, every third layer from -24 to +24. scan2.py OUT RENDER_WORKERS PATCH...: renders 61 layers of the patch's own mesh, scores with syn1 and near2, lists the biggest crack areas with raw views, deletes the volume."""
import sys,os,json,time,shutil
KIT="/tmp/vc/repo/kit"; sys.path[:0]=["/tmp/vc/crack","/tmp/vc/extract",KIT,"/tmp/vc/repo/depthscan"]; os.environ["KIT"]=KIT; O,n=sys.argv[1],int(sys.argv[2]); PP=sys.argv[3:]; sys.argv=["eval.py","syn1"]
import numpy as np,cv2,torch; from depthscan import render; from fast import load,score; from blob import zmap,blobs
os.makedirs(O,exist_ok=True); nets=[load("syn1"),load("near2")]
def okmap(S,sz):
    m=S.shape[0]//2; a=np.asarray(S[m-2:m+3]).astype("f4"); a=cv2.GaussianBlur(a.mean(0)*(a.min(0)>0),(0,0),3); return cv2.erode((cv2.resize((a>45).astype("f4"),sz,interpolation=cv2.INTER_AREA)>.9).astype(np.uint8),np.ones((5,5)))>0
def views(S,Z,D,B,f):
    R=[]
    for m,d,r,c,h,w in B[:8]:
        q=170; r0,c0=int(np.clip(r-q,0,S.shape[1]-2*q)),int(np.clip(c-q,0,S.shape[2]-2*q)); k=S.shape[0]//2-d; g=np.asarray(S[k-1:k+2,r0:r0+2*q,c0:c0+2*q]).astype("f4").mean(0); g-=cv2.GaussianBlur(g,(0,0),30); lo,hi=np.percentile(g,(1,99.6)); g=cv2.resize((np.clip((g-lo)/max(hi-lo,1),0,1)*255).astype(np.uint8),(500,500),interpolation=cv2.INTER_CUBIC); z=Z[D.index(d)][r0//4:(r0+2*q)//4,c0//4:(c0+2*q)//4]; z=cv2.resize((np.clip(z/12,0,1)*255).astype(np.uint8),(500,500),interpolation=cv2.INTER_LINEAR); cv2.putText(g,f"{m} r{r} c{c} d{d:+d}",(6,22),0,.6,255,2); cv2.putText(z,f"{h}x{w} mm grain {EX[len(R)][0]} fib {EX[len(R)][1]:+.2f} br {EX[len(R)][2]:.2f}",(6,22),0,.6,255,2); R.append(np.vstack([g,z]))
    while len(R)<8: R.append(np.zeros((1000,500),np.uint8))
    cv2.imwrite(f,np.vstack([np.hstack(R[:4]),np.hstack(R[4:])]),[1,85])
EX=[]
def grain(S,k,b):                       # share of the hit's box that is far brighter than papyrus or ink: sand and mineral grains (alpha and upsilon: 0.001)
    h,w=[max(24,int(x*1000/9.362/2)) for x in b[4:6]]; r,c=b[2:4]; x=np.asarray(S[k-1:k+2,max(0,r-h):r+h,max(0,c-w):c+w]).astype("f4").mean(0); return float((x>185).mean())
def bright(S,k,b,q):                    # cracked area against the papyrus around it (75th percentiles): 1.10 or more speaks against ink, anything lower says nothing, see README
    h,w=[max(40,int(x*1000/9.362/2)+10) for x in b[4:6]]; r,c=b[2:4]; r0,r1,c0,c1=max(0,r-h-80),min(S.shape[1],r+h+80),max(0,c-w-80),min(S.shape[2],c+w+80); g=np.asarray(S[k,r0:r1,c0:c1]).astype("f4"); u=cv2.resize(q[r0//4:r1//4+1,c0//4:c1//4+1].astype("f4"),(g.shape[1],g.shape[0])); ok=(g>30)&(g<200); I=np.zeros(g.shape,bool); I[max(0,r-h)-r0:r+h-r0,max(0,c-w)-c0:c+w-c0]=True
    a=I&(u>.3)&ok; a=a if a.sum()>1200 else I&ok&(u>=np.percentile(u[I],85)); o=(cv2.dilate(a.astype(np.uint8),np.ones((161,161)))>0)&(u<.1)&ok; return float(np.percentile(g[a],75)/np.percentile(g[o],75)) if a.sum()>200 and o.sum()>2000 else float("nan")
def fib(S,k,b):                         # fibre direction at the hit, best of 3 layers: above 0 = across the page = written side
    from fib3 import val
    r=int(np.clip(b[2]-165,0,S.shape[1]-330)); c=int(np.clip(b[3]-165,0,S.shape[2]-330)); return max(val(S,int(np.clip(k+e,0,S.shape[0]-1)),r,c,330,330) for e in(-2,0,2))
def one(S,name,D=range(-24,25,3)):
    D=list(D); mid=S.shape[0]//2; D=[d for d in D if 4<=mid-d<S.shape[0]-4]; V=[]
    V=[np.stack(v) for v in zip(*[score(S,mid-d,nets) for d in D])]
    ok=okmap(S,V[0].shape[:0:-1]); Z=zmap(V,ok); B=blobs(Z,D); B=[b for b in B if b[0]>=150][:40]; G=[grain(S,mid-b[1],b) for b in B]; F=[fib(S,mid-b[1],b) for b in B]; BR=[bright(S,mid-b[1],b,V[0][D.index(b[1])]) for b in B]; o=sorted(range(len(B)),key=lambda i:(G[i]>.02,-B[i][0])); B=[B[i] for i in o]; EX[:]=[(round(G[i],3),round(F[i],2),round(BR[i],3)) for i in o]; views(S,Z,D,B,f"{O}/{name}.jpg"); np.save(f"{O}/{name}.npy",Z.clip(0,25.5).__mul__(10).astype(np.uint8)); return B,float(ok.mean()*S.shape[1]*S.shape[2]*(9.362e-4)**2)
if __name__=="__main__":
    cfg=json.load(open(KIT+"/scrolls.json"))[os.environ.get("CF_KEY","PHerc1545")]  # CF_KEY=<scroll> for other scrolls (cm2 in the json still assumes 9.362 um)
    for p in PP:
        if ":" in p: name,p=p.split(":")
        else: name=p.strip("/").split("sweeps/")[-1].replace("/","_")
        if os.path.exists(f"{O}/{name}.json") or os.path.exists(f"{O}/{name}.lock"): continue
        try: os.close(os.open(f"{O}/{name}.lock",os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        t=time.time(); vol=None
        try:
            if p.endswith(".npy"): S=np.load(p,mmap_mode="r")
            else:
                W=f"/tmp/vc/crack/w_{name}"; os.makedirs(W,exist_ok=True); vol=W+"/stack.npy"; env={k:v for k,v in os.environ.items() if not k.startswith("AWS_")}; env.update(LAYERS="61",LEVEL="0",COORD_SCALE="1.0"); render(p+("/mesh_full" if os.path.isdir(p+"/mesh_full") else "/mesh"),cfg["volume"],vol,W,env,n,20); S=np.load(vol,mmap_mode="r")
            tr=round(time.time()-t); B,cm=one(S,name); json.dump(dict(patch=p,cm2=round(cm,2),hits=B[:24],grain_fibre=EX[:24]),open(f"{O}/{name}.json","w")); print(name,S.shape,round(cm,1),"cm2 render",tr,"total",round(time.time()-t),"s; masses",[b[0] for b in B[:6]],"grain,fibre,bright",EX[:6],flush=True)
        except Exception as e: print(name,"FAILED",repr(e)[:200],flush=True)
        if vol: shutil.rmtree(W,ignore_errors=True)
        if os.path.exists(f"{O}/{name}.lock"): os.remove(f"{O}/{name}.lock")
