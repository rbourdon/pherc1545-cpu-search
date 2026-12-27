import sys,json,glob,numpy as np; sys.path[:0]=["/tmp/vc/crack"]; from where import vox
K={"alpha":(1802,3042,10841),"ups":(1513,2870,10738),"pi":(1394,2925,10144)}
for f in glob.glob(f"/tmp/vc/crack/out/*{sys.argv[1]}*.json"):
    j=json.load(open(f)); print(f.split("/")[-1])
    for k,b in enumerate(j["hits"][:14]):
        P,n=vox(j["patch"],b[2],b[3],b[1]); q=min(K,key=lambda a:np.linalg.norm(P-np.array(K[a]))); v=np.array(K[q])-P; print(f" #{k+1} mass {b[0]} d{b[1]:+d} r{b[2]} c{b[3]} {b[4]}x{b[5]} mm xyz {np.round(P).astype(int)} grain/fib {j['grain_fibre'][k]} | {q} in-sheet {np.linalg.norm(v-(v@n)*n)*.00936:.1f} mm, across {v@n:+.0f} vox")
