# slit.py DIR r0 r1 c0 c1 [NAME] : does a drawn stroke run along a dark slit? Needs raw.npy, surf.npz (onface.py) and rv4.npz with arrays f, b = reader-v4 front and back maps of the same window (rows r0:r1, columns c0:c1). For every stroke: the share of 1,500 random lines of the same shape within 150 voxels that are brighter. 95 or more at several depths = the stroke follows a slit
import sys,numpy as np,cv2
from skimage.morphology import skeletonize
W=sys.argv[1]+'/'; r0,r1,c0,c1=map(int,sys.argv[2:6]); R=np.load(W+'raw.npy',mmap_mode='r')[:,r0:r1,c0:c1]; z=np.load(W+'rv4.npz'); f=z['f']; b=z['b']
m=np.load(W+'surf.npz')['m'][r0:r1,c0:c1]; D=(-3,0,1,3,5); ims={d:cv2.GaussianBlur(np.asarray(R[17+d]).astype('f4'),(0,0),3) for d in D}; rng=np.random.default_rng(0)
sk=skeletonize(f>.5); n,l=cv2.connectedComponents((f>.5).astype('u1')); tot=[]
print(sys.argv[6] if len(sys.argv)>6 else W,'share of random lines that are brighter (50 = like anywhere, 95+ = runs along a dark slit, 5- = along a bright fibre), at depth',D)
for k in range(1,n):
    y,x=np.nonzero(sk&(l==k)); 
    if len(y)<60: continue
    # split long skeletons in pieces of similar direction
    gy=np.gradient(cv2.GaussianBlur(f,(0,0),6)); 
    ang=np.zeros(len(y)); pts=np.c_[y,x]
    for i,(a,c) in enumerate(pts):
        q=pts[(np.abs(pts-(a,c)).max(1)<16)]; q=q-q.mean(0); u=np.linalg.svd(q,full_matrices=False)[2][0]; ang[i]=np.degrees(np.arctan2(abs(u[0]),abs(u[1])))
    for nm,sel in (('level',ang<35),('upright',ang>55),('slant',(ang>=35)&(ang<=55))):
        if sel.sum()<40: continue
        yy,xx=y[sel],x[sel]; o=[]
        for d in D:
            g=ims[d]; v=g[yy,xx].mean(); ref=[]
            for dy,dx in rng.integers(-150,151,(1500,2)):
                Y,X=yy+dy,xx+dx
                if Y.min()<0 or X.min()<0 or Y.max()>=g.shape[0] or X.max()>=g.shape[1] or m[Y,X].mean()<.98: continue
                ref.append(g[Y,X].mean())
            o.append(100*(np.array(ref)>v).mean() if len(ref)>50 else np.nan)
        print('  col %4d row %4d %-7s %4d px peak %.2f back %.2f |'%(xx.mean()+c0,yy.mean()+r0,nm,sel.sum(),f[yy,xx].mean(),b[yy,xx].mean()),' '.join('%3.0f'%v for v in o))
