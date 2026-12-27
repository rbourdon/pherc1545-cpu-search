"""top.py [n]: the strongest crack areas over all patches, one line per place (hits within 1.2 mm on any mesh are one place)"""
import sys,json,glob,numpy as np; sys.path[:0]=["/tmp/vc/crack"]; from where import vox
H=[]; O="/tmp/vc/crack/out/"
for f in glob.glob(O+"*.json"):
    j=json.load(open(f))
    for k,b in enumerate(j["hits"][:16]):
        g=j["grain_fibre"][k]
        if g[0]>.02: continue
        try: P,_=vox(j["patch"],b[2],b[3],b[1])
        except Exception: continue
        H.append((b[0],f.split("/")[-1][:-5],k+1,b,P,g))
H.sort(key=lambda h:-h[0]); used=[False]*len(H); n=0; A={"alpha":(1802,3042,10841),"upsilon":(1513,2870,10738),"pi":(1394,2925,10144),"left mark":(1594,3040,10166),"upright":(1224,2824,11337),"bar B":(1971,3189,10829),"bar T":(1590,3000,10375)}
for i,h in enumerate(H):
    if used[i]: continue
    m=[x for x in range(i,len(H)) if not used[x] and np.linalg.norm(H[x][4]-h[4])<130]
    for x in m: used[x]=True
    a=min(A,key=lambda q:np.linalg.norm(h[4]-np.array(A[q]))); da=np.linalg.norm(h[4]-np.array(A[a]))*.00936; n+=1
    print(f"{n:2d} mass {h[0]:5d} {h[1].replace('PHerc1545_','')[:24]:24s} #{h[2]:<2d} d{h[3][1]:+3d} xyz {np.round(h[4]).astype(int)} fib {h[5][1]:+.2f} meshes {len(set(H[x][1] for x in m))} {a if da<1.3 else ''} {round(da,1) if da<1.3 else ''}")
    if n>=int((sys.argv+[30])[1] if len(sys.argv)>1 else 30): break
