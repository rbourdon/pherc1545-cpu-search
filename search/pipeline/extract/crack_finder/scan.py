"""Crack-net finder over whole patches at every depth. scan.py MODEL OUT WORKERS PATCH... : renders 61 layers per patch, scores every 3rd layer, keeps the best places with raw views, deletes the volume."""
import sys,os,json,time,glob
KIT="/tmp/vc/repo/kit"; sys.path[:0]=["/tmp/vc/crack",KIT,"/tmp/vc/repo/depthscan"]; os.environ["KIT"]=KIT; M,O,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); PP=sys.argv[4:]; sys.argv=["eval.py",M]
import numpy as np,cv2; from depthscan import render; import eval as E; from scipy import ndimage as ndi
os.makedirs(O,exist_ok=True)
def hits(S,name,k=12):
    zs=range(6,S.shape[0]-5,3); V=np.stack([E.big(S,z) for z in zs]); ok=cv2.erode(cv2.resize((S[S.shape[0]//2]>30).astype("f4"),V.shape[:0:-1],interpolation=cv2.INTER_AREA),np.ones((9,9))) ; V=V*(ok>.9)
    B=np.stack([cv2.blur(v,(15,15)) for v in V]); m=B.max(0); H=[]                 # mean score over a 60 px (0.56 mm) window
    for _ in range(k):
        i=np.unravel_index(m.argmax(),m.shape); H.append((round(float(m[i]),3),int(i[0]*4),int(i[1]*4),int(list(zs)[int(B[:,i[0],i[1]].argmax())]))); m[max(0,i[0]-22):i[0]+23,max(0,i[1]-22):i[1]+23]=0
    np.save(f"{O}/{name}.npy",(V.max(0)*255).astype(np.uint8)); return H,float((B.max(0)>.5).mean())
def views(S,H,f):
    R=[]
    for s,r,c,z in H[:8]:
        q=80; r0,c0=int(np.clip(r-q,0,S.shape[1]-2*q)),int(np.clip(c-q,0,S.shape[2]-2*q)); g=np.asarray(S[z-1:z+2,r0:r0+2*q,c0:c0+2*q]).astype("f4").mean(0); lo,hi=np.percentile(g,(1,99.6)); g=cv2.resize((np.clip((g-lo)/max(hi-lo,1),0,1)*255).astype(np.uint8),(400,400),interpolation=cv2.INTER_CUBIC); cv2.putText(g,f"{s:.2f} r{r} c{c} z{z-30:+d}",(6,20),0,.6,255,2); R.append(g)
    while len(R)<8: R.append(np.zeros((400,400),np.uint8))
    cv2.imwrite(f,np.vstack([np.hstack(R[:4]),np.hstack(R[4:])]),[cv2.IMWRITE_JPEG_QUALITY,88])
if __name__=="__main__":
    cfg=json.load(open(KIT+"/scrolls.json"))["PHerc1545"]
    for p in PP:
        name=p.strip("/").split("sweeps/")[-1].replace("/","_"); t=time.time()
        if os.path.exists(f"{O}/{name}.json"): continue
        if p.endswith(".npy"): S=np.load(p,mmap_mode="r"); vol=None; name=p.strip("/").split("/")[-2]
        else:
            W=f"/tmp/vc/crack/w_{name}"; os.makedirs(W,exist_ok=True); vol=W+"/stack.npy"; env={k:v for k,v in os.environ.items() if not k.startswith("AWS_")}; env.update(LAYERS="61",LEVEL="0",COORD_SCALE="1.0"); mesh=p+("/mesh_full" if os.path.isdir(p+"/mesh_full") else "/mesh"); render(mesh,cfg["volume"],vol,W,env,n,20); S=np.load(vol)
        tr=round(time.time()-t); H,a=hits(S,name); views(S,H,f"{O}/{name}.jpg"); json.dump(dict(patch=p,hits=H,area_over_half=a),open(f"{O}/{name}.json","w")); print(name,S.shape,"render",tr,"s, total",round(time.time()-t),"s; best",[h[0] for h in H[:6]],"area>.5 %.4f"%a,flush=True)
        if vol: import shutil; shutil.rmtree(W)
