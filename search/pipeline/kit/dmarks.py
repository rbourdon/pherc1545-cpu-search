"""dmarks.py SCAN_DIR [N]: the N largest letter-sized marks over all depths of a depthscan.py folder, each outlined on the raw scan slice
of its own depth (top) and bare below it. Writes SCAN_DIR/marks_0.jpg, marks_1.jpg (ten per sheet), about 5 s. Look for strokes that do NOT
follow holes, gaps, single fibres or foam-like tissue; cracks alone are no proof (see depthscan/PHerc1545/s042/blot_vs_alpha.jpg)."""
import sys, glob, os, numpy as np, cv2
O=sys.argv[1].rstrip("/"); N=int(sys.argv[2]) if len(sys.argv)>2 else 20; L=[]
um=9.362; mm=lambda q:q*1000/um
for f in sorted(glob.glob(f"{O}/depth_*.png")):
    d=os.path.basename(f)[6:9]; g=cv2.GaussianBlur(cv2.imread(f,0),(0,0),4); n,lab,st,ce=cv2.connectedComponentsWithStats((g>115).astype(np.uint8))
    for i in range(1,n):
        x,y,w,h,a=st[i]; m=g[y:y+h,x:x+w][lab[y:y+h,x:x+w]==i].mean()
        if max(w,h)<mm(1.4) or max(w,h)>mm(7): continue
        L.append((float(a)**.5*m*(1.3 if min(w,h)>mm(1.2) else 1),d,y+h//2,x+w//2,w,h))
L.sort(reverse=True); T=[]; print(len(L),"letter-sized marks")
for s,d,r,c,w,h in L[:N]:
    ink=cv2.imread(f"{O}/depth_{d}.png",0); ct=cv2.imread(f"{O}/ct_{d}.jpg",0); H=max(230,int(max(w,h)*.62)); r=int(np.clip(r,H,ct.shape[0]-H)); c=int(np.clip(c,H,ct.shape[1]-H))
    k=500; q=np.s_[r-H:r+H,c-H:c+H]; g=cv2.resize(ct[q],(k,k),interpolation=cv2.INTER_CUBIC); i=cv2.resize(ink[q],(k,k)); o=(g*.75).astype(np.uint8); cv2.drawContours(o,cv2.findContours((i>127).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0],-1,255,2)
    cv2.putText(o,f"{d} r{r} c{c}",(8,26),0,.7,255,2); T.append(cv2.copyMakeBorder(np.vstack([o,g]),0,8,0,4,cv2.BORDER_CONSTANT,value=255))
z=T[0]*0
for p in range(0,len(T),10):
    b=T[p:p+10]+[z]*(-len(T[p:p+10])%5); cv2.imwrite(f"{O}/marks_{p//10}.jpg",np.vstack([np.hstack(b[j:j+5]) for j in range(0,len(b),5)]),[1,88])
