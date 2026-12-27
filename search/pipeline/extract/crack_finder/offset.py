"""offset.py PATCH OUT D [ROW COL SIZE]: copy of a sweep patch with its mesh moved D layers along its own normal (same sign as scan2.py's depth), so that a hit's sheet lies at depth 0 for look.py and read_spot.py"""
import sys,os,json,shutil,numpy as np,tifffile,cv2; p,o,D=sys.argv[1].rstrip("/"),sys.argv[2],float(sys.argv[3]); m="mesh_full" if os.path.isdir(p+"/mesh_full") else "mesh"; os.makedirs(o+"/"+m,exist_ok=True)
X=np.stack([tifffile.imread(f"{p}/{m}/{a}.tif") for a in "xyz"],-1).astype("f8"); ok=(X>0).all(-1); W=ok.astype("f4"); s=lambda a:cv2.GaussianBlur(a,(0,0),2.0)
F=np.stack([s((X[...,k]*W).astype("f4"))/np.maximum(s(W),1e-3) for k in range(3)],-1).astype("f8"); du=np.gradient(F,axis=1); dv=np.gradient(F,axis=0); n=np.cross(du,dv); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
Y=np.where(ok[...,None],X-n*D,X)
for k,a in enumerate("xyz"): tifffile.imwrite(f"{o}/{m}/{a}.tif",Y[...,k].astype("f4"))
for f in os.listdir(f"{p}/{m}"):
    if f not in("x.tif","y.tif","z.tif") and os.path.isfile(f"{p}/{m}/{f}"): shutil.copy(f"{p}/{m}/{f}",f"{o}/{m}/{f}")
for f in os.listdir(p):
    if f.endswith(".json") and os.path.isfile(f"{p}/{f}"): shutil.copy(f"{p}/{f}",f"{o}/{f}")
print("moved",D,"layers;",int(ok.sum()),"points; mean shift",np.round(np.linalg.norm((Y-X)[ok],axis=-1).mean(),2))
