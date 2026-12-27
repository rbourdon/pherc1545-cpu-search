#!/usr/bin/env python3
"""patch.py NAME X Y Z YSIGN [NODES WIDE]   (python -I, env WORK, KIT; SCROLL=PHerc1545)
Follow the papyrus sheet through ONE place, starting from nothing but its coordinates, then read it on its written face with onface.py.
For a mark from the block search: does it stand alone, or in a line? Default 3,600 nodes (about 1.3 cm2), a third wider than high.
YSIGN +1: written side looks to larger y (hits on face `smaller`), -1: to smaller y (face `larger`).
Steps: bent start patch of 9 x 9 nodes fitted to the organisers' surface map round the place (a few seconds) -> tracer/sheettrace.py -> depthscan/onface/onface.py.
Output in $WORK/NAME/: start/, trace.log, mesh0/ (link to the trace) and what onface.py writes (table.txt, picture.jpg, mesh/ ...).
"fit" printed first is the mean of the surface map on the start patch: 0.55 good, below 0.3 torn or crumpled papyrus, don't trust the trace.
A sheet can still slip: check marks further than 5 mm away with a section or a second start. FOLLOW_ONLY=1 stops after the trace."""
import sys,os,json,time,subprocess,glob; K0='/tmp/vc/repo/'; sys.path[:0]=[K0+'kit']; os.environ.setdefault('KIT',K0+'kit')
import numpy as np,tifffile as t; from scipy.ndimage import gaussian_filter as gf,map_coordinates as mc; from scipy.optimize import minimize; from concurrent.futures import ThreadPoolExecutor as TP
def local(x,y,z,key):
    """Curved patch y = f(x, z) through the place that lies best on one white line of the surface map."""
    import sheetgrow as G; v=G.zarr_arr(json.load(open(K0+'kit/scrolls.json'))[key]['surface'],0); lo=np.array([z,y,x]).astype(int)-128; V=np.zeros((256,)*3,'f4'); ch=v.chunks[0]
    def g(k): a=np.maximum(lo,k*ch); b=np.minimum(lo+256,(k+1)*ch); V[tuple(slice(*q) for q in zip(a-lo,b-lo))]=v[tuple(slice(int(p),int(q)) for p,q in zip(a,b))]
    with TP(8) as p: list(p.map(g,[lo//ch+np.array(k) for k in np.ndindex(*((lo+255)//ch-lo//ch+1))]))
    S=gf(V/max(V.max(),1),1.5)
    def grid(R,st): r=np.arange(-R,R+1,st); a,b=np.meshgrid(r,r); m=a*a+b*b<=R*R; return a[m].astype('f4'),b[m].astype('f4')
    Y=lambda q,a,b: q[0]+q[1]*a+q[2]*b+(q[3]*a*a+q[4]*b*b+q[5]*a*b)/100
    val=lambda q,g: mc(S,[g[1]+z-lo[0],Y(q,*g)+y-lo[1],g[0]+x-lo[2]],order=1,mode='constant').mean()
    g1=grid(22,4); B=sorted(((val((o,p,q,0,0,0),g1)-.004*abs(o),o,p,q) for o in range(-7,8) for p in np.arange(-2,2.01,.12) for q in np.arange(-1.2,1.21,.12)),reverse=True); top=[]; R=[]
    for s in B:
        if all(abs(s[1]-u[1])>2 or abs(s[2]-u[2])>.3 or abs(s[3]-u[3])>.3 for u in top): top.append(s)
        if len(top)==6: break
    for s in top:
        q=np.array([s[1],s[2],s[3],0,0,0.])
        for rad in (32,48,68,90): gg=grid(rad,5); q=minimize(lambda w:-val(w,gg)+.0005*w[0]**2,q,method='Nelder-Mead',options=dict(maxiter=260,initial_simplex=q+np.vstack([np.zeros(6),np.diag([1.5,.08,.08,.12,.12,.12])]))).x
        R.append((val(q,gg)-.004*abs(q[0]),q))
    f,q=max(R,key=lambda r:r[0]); return f,q,lambda a,b: y+Y(q,a,b)
def main():
    name=sys.argv[1]; x,y,z=map(float,sys.argv[2:5]); ys=sys.argv[5]; nodes,wide=(sys.argv[6:8]+['3600','1.33'][len(sys.argv[6:8]):]); key=os.environ.get('SCROLL','PHerc1545'); W=os.environ.get('WORK','/tmp/patch')+'/'+name+'/'; t0=time.time(); os.makedirs(W+'start',exist_ok=True)
    f,q,Y=local(x,y,z,key); o=(np.arange(9)-4)*20.; a,b=np.meshgrid(o/np.hypot(1,q[1]),o/np.hypot(1,q[2]))
    for k,c in zip('xyz',(x+a,Y(a,b),z+b)): t.imwrite(W+f'start/{k}.tif',c.astype('f4'))
    print(f'fit {f:.2f}, {q[0]:+.1f} voxels from the place, slope along x {q[1]:.2f}, z {q[2]:.2f}, {time.time()-t0:.0f} s',flush=True)
    with open(W+'trace.log','w') as L: subprocess.run([sys.executable,'-I',K0+'tracer/sheettrace.py',key,'--start',W+'start','--name',name,'--out',W+'trace','--nodes',nodes,'--wide',wide,'--seconds',os.environ.get('SECONDS_','150'),'--checks',os.environ.get('CHECKS','0')],stdout=L,stderr=L,env={**os.environ,'NUMBA_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    B=[]
    for p in glob.glob(W+'trace/**/mesh*/x.tif',recursive=True): c=np.stack([t.imread(p[:-5]+k+'.tif') for k in 'xyz'],-1); m=c[...,2]>0; B.append((float(np.linalg.norm(c[m]-[x,y,z],axis=1).min())>25,'mesh_full' in p,-int(m.sum()),os.path.dirname(p)))
    if not B: print('no trace, see',W+'trace.log'); return
    B.sort(); print('trace',B[0][3],-B[0][2],'nodes',f'{time.time()-t0:.0f} s',flush=True); os.path.lexists(W+'mesh0') and os.remove(W+'mesh0'); os.symlink(B[0][3],W+'mesh0')
    if os.environ.get('FOLLOW_ONLY'): return
    subprocess.run([sys.executable,'-I',K0+'depthscan/onface/onface.py',B[0][3],name,ys],check=True,env={**os.environ,'WORK':os.environ.get('WORK','/tmp/patch'),'OMP_NUM_THREADS':'1'})
if __name__=='__main__': main()
