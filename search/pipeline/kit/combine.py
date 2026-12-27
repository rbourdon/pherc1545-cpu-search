"""combine.py [KEY]: where an ink reader's mark (depthscan/) and a crack area of the ink-free crack finder (extract/crack_finder/scan1545/) fall on the same place and layer.
Prints hits by crack mass with: reader level there, letter-size of the mark, grain share, fibre direction (>0 = written face), brightness against the papyrus around (ink 0.94-1.07, residue 1.10+)."""
import json,glob,os,sys,numpy as np,cv2,tifffile
from concurrent.futures import ThreadPoolExecutor
V="/tmp/vc/repo/"; S=V+"extract/crack_finder/scan1545/"; R=[]
def one(f):
    j=json.load(open(f)); P=j["patch"].rstrip("/"); b=os.path.basename(P); par=os.path.basename(os.path.dirname(P)); O=[]
    c=[d for d in glob.glob(V+"depthscan/PHerc1545/*/scan.json")]
    d=next((q for q in c if json.load(open(q))["patch"].rstrip("/").split("sweeps/")[-1]==P.split("sweeps/")[-1]),None)
    if not d: return (b,None,[])
    q=json.load(open(d)); D=os.path.dirname(d); src=P+"/mesh_full" if os.path.exists(P+"/mesh_full/x.tif") else P+"/mesh"
    h,w=tifffile.imread(src+"/x.tif").shape; up=20; t=np.radians(q["levelled"]["turn_deg"]); fl=q["side"]["mirrored"]; G={}
    for k,x in enumerate(j["hits"]):
        m,dd,r,cc=x[:4]; s=-dd if fl else dd; dx,dy=cc/up-w/2,r/up-h/2; u=dx*np.cos(t)+dy*np.sin(t); v=-dx*np.sin(t)+dy*np.cos(t); u=-u if fl else u; best=(0,None)
        for z in sorted(q["depths"],key=lambda z:abs(z-s))[:2]:
            if abs(z-s)>9: continue
            if z not in G: G[z]=cv2.imread(f"{D}/depth_{z:+03d}.png",0)
            g=G[z]; y,xx=int(v*up+g.shape[0]/2),int(u*up+g.shape[1]/2); a=g[max(0,y-50):y+50,max(0,xx-50):xx+50]
            if a.size and np.percentile(a,75)>best[0]: best=(float(np.percentile(a,75)),z,y,xx)
        O.append((b[:4] if "s052rows" not in P else "x52"+b[:4],k+1,m,s,best,x[4:6],(j.get("grain_fibre") or [[None]*3]*40)[k]))
    return (P.split("sweeps/")[-1],os.path.basename(D),O)
with ThreadPoolExecutor(8) as ex: A=list(ex.map(one,sorted(glob.glob(S+"*.json"))))
print("no depth scan:",[a[0] for a in A if not a[1]]); L=[(o,a[1]) for a in A for o in a[2]]; L=[x for x in L if x[0][4][0]>105]; L.sort(key=lambda x:-x[0][2]); print(sum(len(a[2]) for a in A),"crack areas,",len(L),"on a reader's mark")
for o,d in L[:45]: print(f"{d:9s} #{o[1]:2d} mass {o[2]:5d} depth {o[3]:+3d} ink {o[4][0]:.0f} at {o[4][1]:+d} r{o[4][2]} c{o[4][3]} {o[5]} mm grain/fib/bright {o[6]}")
