import sys,json,glob,numpy as np; sys.path[:0]=["/tmp/vc/crack"]; from where import rd,vox
H=[]
for f in sorted(glob.glob("/tmp/vc/crack/out/*.json"))+[g for g in glob.glob("/tmp/vc/crack/old/*.json")]:
    j=json.load(open(f)); n=f.split("/")[-1][:-5]
    if any(h[0]==n for h in H): continue
    X=None
    for k,b in enumerate(j["hits"][:16]):
        try: P,_=vox(j["patch"],b[2],b[3],b[1])
        except Exception: continue
        g=j.get("grain_fibre",[[None,None]]*40)[k]; H.append((n,k+1,b,P,g))
A={"alpha":(1802,3042,10841),"upsilon":(1513,2870,10738),"pi":(1394,2925,10144)}
for n,k,b,P,g in H:
    d={a:np.linalg.norm(P-np.array(v))*.00936 for a,v in A.items()}; a=min(d,key=d.get)
    near=[f"{m}#{q}" for m,q,_,Q,_ in H if m!=n and np.linalg.norm(P-Q)<130]
    if d[a]<6 or near or "-a" in sys.argv: print(f"{n[:30]:30s} #{k:2d} mass {b[0]:5d} r{b[2]} c{b[3]} d{b[1]:+d} {b[4]}x{b[5]} xyz {np.round(P).astype(int)} {a} {d[a]:.1f} mm grain/fib {g} also {near}")
