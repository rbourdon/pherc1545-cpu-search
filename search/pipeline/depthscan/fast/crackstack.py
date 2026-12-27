"""cs.py KEY PATCHNAME OUT: crack finder on the levelled 121-layer stack that ds.py leaves behind, depths -48..48 step 3 (same sign as the depth scan)."""
import sys,json,os,time
key,name,out=sys.argv[1:4]; sys.argv=["scan2k.py",out,"1"]; sys.path[:0]=["/tmp/vc/crack"]
import numpy as np, scan2k as Q
t=time.time(); vol=f"/tmp/vc/depthscan/{key}_{name}/stack.npy"; S=np.load(vol,mmap_mode="r"); B,cm=Q.one(S,name.split("_")[0]+"_cracks",range(-48,49,3))
json.dump(dict(cm2=round(cm,2),hits=B[:24],grain_fibre_bright=Q.EX[:24]),open(f"{out}/{name.split('_')[0]}_cracks.json","w")); print(name,S.shape,round(cm,1),"cm2",round(time.time()-t),"s",[(b,e) for b,e in zip(B[:6],Q.EX[:6])])
