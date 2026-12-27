"""look.py OUT PATCH ROW COL [SIZE] : level a piece, render 61 layers, score cracks -24..+24, save stack, z map and a sheet of raw layers + map"""
import sys,os,json,time
KIT="/tmp/vc/repo/kit"; A=sys.argv[1:]; sys.path[:0]=["/tmp/vc/crack","/tmp/vc/extract",KIT,"/tmp/vc/repo/depthscan"]; os.environ["KIT"]=KIT; os.environ.update(OMP_NUM_THREADS="1",OMP_WAIT_POLICY="passive")
from read_spot import level_mesh; from depthscan import render; import side as Sd, numpy as np
W,P,r,c=A[0],A[1],int(A[2]),int(A[3]); n=int(A[4]) if len(A)>4 else 1300; key=A[5] if len(A)>5 else "PHerc1545"; os.makedirs(W,exist_ok=True); cfg=json.load(open(KIT+"/scrolls.json"))[key]; t=time.time(); src=P+("/mesh_full" if os.path.isdir(P+"/mesh_full") else "/mesh")
s=Sd.side(cfg,src); lev=level_mesh(src,W+"/mesh",(r,c),n,0,None,flip=s["mirrored"]); json.dump([s,lev],open(W+"/lev.json","w"),default=float); print(s,lev,flush=True)
env={k:v for k,v in os.environ.items() if not k.startswith("AWS_")}; env.update(LAYERS="61",LEVEL="0",COORD_SCALE=str(cfg.get("coord_scale",1.0))); render(W+"/mesh",cfg["volume"],W+"/stack.npy",W,env,2,20); print("rendered",round(time.time()-t),flush=True)
