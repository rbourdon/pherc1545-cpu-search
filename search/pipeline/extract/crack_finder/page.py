"""page.py OUT.jpg [skip-list-file]: raw tiles of the hits not yet looked at, 36 a page; skips hits within 3 mm of the known letters"""
import sys,json,glob,os,numpy as np,cv2; sys.path[:0]=["/tmp/vc/crack"]; from where import vox
K=[(1802,3042,10841),(1513,2870,10738),(1394,2925,10144)]; O="/tmp/vc/crack/out/"; seen=O+"seen.txt"; done=set(open(seen).read().split()) if os.path.exists(seen) else set(); T=[]; used=[]
for f in sorted(glob.glob(O+"*.json"),key=os.path.getmtime):
    n=os.path.basename(f)[:-5]
    if n in done or len(T)>30: continue
    j=json.load(open(f)); im=cv2.imread(f[:-5]+".jpg",0); used.append(n)
    for k,b in enumerate(j["hits"][:8]):
        g=j["grain_fibre"][k]
        if g[0]>.02: continue
        P,_=vox(j["patch"],b[2],b[3],b[1]); near=min(np.linalg.norm(P-np.array(q)) for q in K)*.00936
        t=im[(k//4)*1000:(k//4)*1000+500,(k%4)*500:(k%4)*500+500]; t=cv2.resize(t,(330,330),interpolation=cv2.INTER_AREA); cv2.rectangle(t,(0,0),(330,16),0,-1); cv2.putText(t,f"{n.replace('PHerc1545_','')[:9]}#{k+1} m{b[0]} d{b[1]:+d} f{g[1]:+.2f}"+(f" NEAR {near:.1f}" if near<3 else ""),(2,12),0,.42,255,1); T.append(t)
while len(T)%6: T.append(np.zeros((330,330),np.uint8))
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[i:i+6]) for i in range(0,len(T),6)]),[1,88]); open(seen,"a").write("\n".join(used)+"\n"); print(used,len(T))
