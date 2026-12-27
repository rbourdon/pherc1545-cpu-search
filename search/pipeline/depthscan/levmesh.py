"""levmesh.py PATCH_DIR KEY OUT_MESH_DIR: the levelled mesh a depth scan would use for this patch (same calls as depthscan_fast.py), without rendering.
Prints the levelling. Use with where.py / px2xyz.py when the scan ran on another machine."""
import sys,os,json
HERE='/tmp/vc/repo/depthscan'; KIT=os.path.join(HERE,"..","kit"); EXT=os.path.join(HERE,"..","extract")
sys.path.insert(0,KIT); sys.path.insert(0,EXT); os.environ.setdefault("KIT",KIT)
import numpy as np,tifffile,side
from read_spot import level_mesh
P,key,W=sys.argv[1].rstrip("/"),sys.argv[2],sys.argv[3]; cfg=json.load(open(f"{KIT}/scrolls.json"))[key]; os.makedirs(W,exist_ok=True)
src=f"{P}/mesh_full" if os.path.exists(f"{P}/mesh_full/x.tif") else f"{P}/mesh"
sd={k:(v.item() if hasattr(v,"item") else v) for k,v in side.side(cfg,f"{P}/mesh").items()}
h,w=tifffile.imread(f"{src}/x.tif").shape; up=round(1/json.load(open(f"{src}/meta.json"))["scale"][0]); ctr=(h*up/2,w*up/2)
turn=level_mesh(src,W,ctr,h*up,0,None,sd["mirrored"])["turn_deg"]; r=np.radians(turn)
lev=level_mesh(src,W,ctr,int(h*up*(abs(np.cos(r))+abs(np.sin(r)))),0,turn,sd["mirrored"]); print(sd,lev)
