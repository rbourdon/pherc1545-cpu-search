"""crackrank.py X0 Z0 [i0 i1 OUT.jpg] : rank the places of a tile where cracks and ink fall together, and draw places i0 to i1-1.
Needs the tile's local folder with H.npy, ink/*.png and crk/ (crack maps and two raw layers a level, written by crk_read.py). KMIN, KMAX in the environment limit the levels.
CRACKS=1 in the environment: rank by cracks alone, for a tile done with crk_first.sh (work folder ending in _crk).
Score = area where the crack nets and argus-v3 are both on, within 1.4 mm. Residue ranks high too: look at the raw layers, then follow the sheet before believing a place."""
import sys,os,glob,json,pickle,numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor as X
x0,z0=int(sys.argv[1]),int(sys.argv[2]); CR=os.environ.get('CRACKS')=='1'; W=f"/tmp/vc/blanket/{os.environ.get('SCROLL','PHerc1545')}_x{x0}_z{z0}"; W+='_crk' if CR and os.path.exists(W+'_crk') else ''; H=np.load(W+'/H.npy',mmap_mode='r'); K=np.zeros((75,75),'f4'); cv2.circle(K,(37,37),37,1,-1); MM=16*.009362**2
def one(k):
    P=[]; c=cv2.GaussianBlur(np.load(f'{W}/crk/{k:03d}.npz')['c'].max(0),(0,0),2.0)
    for f in ('-' if CR else 'bf'):
        p=f'{W}/ink/{k:04d}{f}.png'
        if not CR and not os.path.exists(p): continue
        i=255 if CR else cv2.resize(cv2.imread(p,0),(480,480),interpolation=cv2.INTER_AREA); h=((c>(165 if CR else 140))&(np.full_like(c,255)>0 if CR else i>115)).astype('f4'); s=cv2.GaussianBlur(cv2.filter2D(h,-1,K,borderType=cv2.BORDER_CONSTANT),(0,0),4); d=cv2.dilate(s,np.ones((41,41)))
        for r,q in zip(*np.nonzero((s==d)&(s>15))):
            if h[max(0,r-37):r+38,max(0,q-37):q+38].sum()>10: P.append((round(float(s[r,q])*MM,3),k,int(q*4+2+x0),int(H[k][min(r//2,239),min(q//2,239)]),int(r*4+2+z0),f))
    return P
def rank():
    ks=[int(os.path.basename(f)[:3]) for f in glob.glob(W+'/crk/*.npz')]; ks=[k for k in ks if int(os.environ.get('KMIN',0))<=k<=int(os.environ.get('KMAX',9999))]
    with X(2) as ex: P=sorted((p for r in ex.map(one,ks,chunksize=8) for p in r),reverse=True)
    keep=[]
    for p in P:
        if len(keep)<400 and not any(abs(p[2]-q[2])+abs(p[4]-q[4])<250 and abs(p[1]-q[1])<=6 for q in keep): keep.append(p)
    pickle.dump(keep,open(W+'/crackrank.pkl','wb')); print(len(ks),'levels',len(keep),'places')
    for i,p in enumerate(keep[:40]): print(i,f'{p[0]:.2f} mm2 level {p[1]}{p[5]} x {p[2]} y {p[3]} z {p[4]}')
def draw(i0,i1,out,S=130):
    P=pickle.load(open(W+'/crackrank.pkl','rb')); T=[]
    for i in range(i0,min(i1,len(P))):
        s,k,x,y,z,f=P[i]; r0,c0=min(max(0,z-z0-S),1920-2*S)//4*4,min(max(0,x-x0-S),1920-2*S)//4*4; w=np.load(f'{W}/crk/{k:03d}.npz')['c'][:,r0//4:(r0+2*S)//4,c0//4:(c0+2*S)//4]; j=int((w>140).sum((1,2)).argmax())
        ik=np.zeros((2*S,2*S),'u1') if f=='-' else cv2.imread(f'{W}/ink/{k:04d}{f}.png',0)[r0:r0+2*S,c0:c0+2*S]; I=[]
        for d in ((0,3) if j==0 else (3,0)):
            p=f'{W}/crk/{k:03d}_{d}.jpg'; q=cv2.imread(p,0)[r0:r0+2*S,c0:c0+2*S] if os.path.exists(p) else np.zeros((2*S,2*S),'u1'); I.append(cv2.cvtColor(cv2.resize(cv2.createCLAHE(2,(4,4)).apply(q),(480,480),interpolation=cv2.INTER_CUBIC),8))
        J=I[0].copy()
        for m,col in (((w.max(0)>140),(0,140,255)),((ik>115),(0,255,255))): cv2.drawContours(J,cv2.findContours(cv2.resize(m.astype('u1'),(480,480),interpolation=cv2.INTER_NEAREST),0,2)[0],-1,col,2)
        for a,b in (((255,)*3,4),((0,0,200),2)): cv2.putText(J,f'{i}: {k}{f} {x} {y} {z}',(5,20),0,.6,a,b)
        T.append(cv2.copyMakeBorder(np.vstack([J,I[0]]),0,4,0,4,0,value=(255,)*3))
    while len(T)%4: T.append(T[0]*0)
    cv2.imwrite(out,np.vstack([np.hstack(T[i:i+4]) for i in range(0,len(T),4)]),[1,88])
if __name__=='__main__':
    if len(sys.argv)>3: draw(int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
    else: rank()
