"""Render a mesh traced on PHerc1203's 9.36 um scan from the sharper 2.4 um scan (pyramid level 2, 9.612 um voxels).
render2um.py MESH_DIR OUT.npy [LAYERS=25]   writes OUT.npy (layers, H, W; 9.612 um in all three axes) and OUT.json (crop origin).
Only the part of the mesh inside the 2.4 um scan (z above ~7940 in the 9.36 um scan) is kept."""
import sys,os,json,numpy as np,tifffile,cv2,zarr
from scipy.ndimage import map_coordinates
mesh,out=sys.argv[1:3]; L=int(sys.argv[3]) if len(sys.argv)>3 else 25; h=L//2
T=json.load(open(os.environ.get("A2B","/tmp/vc/repo/kit/PHerc1203_9um_to_2um.json"))); M,t=np.array(T["M"]),np.array(T["t"])
zarr.config.set({"async.concurrency":32}); V=zarr.open_array(store=zarr.storage.FsspecStore.from_url("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr/2",read_only=True),mode="r")
A=np.stack([tifffile.imread(f"{mesh}/{c}.tif") for c in "zyx"],-1).astype(np.float64); ok=(A>0).all(-1); f=20*9.362/9.612
P=((A@M.T+t)-1.5)/4; ok&=(P[...,0]>h+2)&(P[...,0]<V.shape[0]-h-3); r,c=np.where(ok)
if not len(r): sys.exit("mesh outside the 2.4 um scan")
r0,r1,c0,c1=max(r.min()-1,0),r.max()+2,max(c.min()-1,0),c.max()+2; P,ok=P[r0:r1,c0:c1],ok[r0:r1,c0:c1]; H,W=int(round(P.shape[0]*f)),int(round(P.shape[1]*f))
good=(A[r0:r1,c0:c1]>0).all(-1); Q=np.where(good[...,None],P,0).astype(np.float32); Q=np.stack([cv2.resize(Q[...,k],(W,H),interpolation=cv2.INTER_LINEAR) for k in range(3)],-1)
m=cv2.erode(cv2.resize(ok.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST),np.ones((41,41),np.uint8))>0
n=np.cross(np.gradient(Q[...,::-1],axis=1),np.gradient(Q[...,::-1],axis=0))[...,::-1]; n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9   # same direction as render_seg.py: cross(du,dv) in xyz
o=np.zeros((L,H,W),np.uint8); S=192; off=np.arange(-h,h+1)
for y in range(0,H,S):
    for x in range(0,W,S):
        k=m[y:y+S,x:x+S]
        if not k.any(): continue
        p=Q[y:y+S,x:x+S][k]; q=(p[None]+off[:,None,None]*n[y:y+S,x:x+S][k][None]).reshape(-1,3); lo=np.maximum(np.floor(q.min(0)).astype(int)-1,0); hi=np.ceil(q.max(0)).astype(int)+2
        b=np.asarray(V[tuple(slice(a,z) for a,z in zip(lo,hi))]); v=map_coordinates(b,(q-lo).T,order=1).reshape(L,-1); o[:,y:y+S,x:x+S][:,k]=v
np.save(out,o); json.dump({"mesh":mesh,"grid_origin_rc":[int(r0),int(c0)],"px_per_cell":f,"um":9.612,"cm2":round(float(m.sum())*(9.612e-4)**2,2),"filled":round(float((o[h][m]>0).mean()),3)},open(out[:-4]+".json","w")); print(out,o.shape,open(out[:-4]+".json").read())
