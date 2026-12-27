# spotink.py STACK.npy ROW COL HALF OUT.jpg DEPTH...: argus-v3 on a window of a kept depth-scan stack at the given depths (same slab rule as depthscan.read), plus raw layers
import sys,os,time,numpy as np,cv2
sys.path[:0]=['/tmp/vc/repo/extract','/tmp/vc/repo/kit']; os.environ.setdefault('KIT','/tmp/vc/repo/kit')
import torch,zoo; torch.set_num_threads(1)
st,r,c,q,out=sys.argv[1],*map(int,sys.argv[2:5]),sys.argv[5]; D=[int(x) for x in sys.argv[6:]]
v=np.load(st,mmap_mode='r'); net=zoo.load('argus3'); L=v.shape[0]; T=[]
for s in D:
    k=L//2-s; sl=np.ascontiguousarray(v[k-net.D//2:k+net.D//2+1,r-q:r+q,c-q:c+q][::-1]); t=time.time(); m=net.raw(sl,.75,1)
    a=cv2.resize((np.clip(m,0,1)*255).astype('u1'),(440,440)); cv2.putText(a,'argus %+d'%s,(6,26),0,.8,255,2)
    g=np.asarray(v[k-1:k+2,r-q:r+q,c-q:c+q]).astype('f4').mean(0); g-=cv2.GaussianBlur(g,(0,0),30); lo,hi=np.percentile(g,(1,99.6)); g=cv2.resize(((g-lo)/(hi-lo)*255).clip(0,255).astype('u1'),(440,440))
    T.append(np.vstack([a,g])); print(s,round(time.time()-t),'s',flush=True)
cv2.imwrite(out,np.hstack(T),[cv2.IMWRITE_JPEG_QUALITY,88])
