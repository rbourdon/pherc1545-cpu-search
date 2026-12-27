"""both.py SCAN_DIR KEY PATCHNAME: every letter-size ink mark of a depth scan, scored by the crack map (cs.py) summed over its strokes (z above 5, the crack finder's own mass), best of depths d-6..d+6. WARNING: not a ranking to trust. On PHerc1545 s001 the known alpha (row 690 col 1709) comes 6th with mass 159, against 1693 for the top mark; an earlier contrast version put it 14th. Use it only to view marks over the raw layers, never to rank or reject.
Writes both.txt and both.jpg (top 10: outline on the raw layer where the cracks peak, and bare)."""
import sys,glob,os,json,numpy as np,cv2
O,key,name=sys.argv[1:4]; s=os.path.basename(O); Z=np.load(f"{O}/{s}_cracks.npy").astype("f4")/10; D=list(range(-48,49,3)); D=D[-len(Z):] if len(Z)<33 else D; L=[]
for f in sorted(glob.glob(f"{O}/depth_*.png")):
    d=int(os.path.basename(f)[6:9]); g=cv2.GaussianBlur(cv2.imread(f,0),(0,0),4); n,lab,st,ce=cv2.connectedComponentsWithStats((g>115).astype(np.uint8))
    for i in range(1,n):
        x,y,w,h,a=st[i]
        if not 160<=max(w,h)<=800: continue
        p=80; r0,c0=max(0,y-p),max(0,x-p); m=(lab[r0:y+h+p,c0:x+w+p]==i).astype(np.uint8); q=lambda u:cv2.resize(u,(u.shape[1]//4,u.shape[0]//4),interpolation=cv2.INTER_AREA)
        mq=q(cv2.dilate(m,np.ones((21,21)))*255)>127; best=(-9,0)
        for k,dd in enumerate(D):
            if abs(dd-d)<=6:
                z=Z[k][r0//4:r0//4+mq.shape[0],c0//4:c0//4+mq.shape[1]]; best=max(best,(float((np.clip(z-5,0,None)*mq[:z.shape[0],:z.shape[1]]).sum()),dd))
        L.append((round(best[0]),best[1],d,int(y+h//2),int(x+w//2),round(float(h)*.00864,1),round(float(w)*.00864,1)))
L.sort(reverse=True); open(f"{O}/both.txt","w").write("crack mass, crack depth, ink depth, row, col, height mm, width mm\n"+"\n".join(map(str,L))); print(len(L),L[:6]); T=[]
for v,dd,d,r,c,h,w in L[:10]:
    e=2*round(dd/2); f=f"/tmp/vc/slices/{key}_{name}/{e:+03d}.jpg"; g=cv2.imread(f,0) if os.path.exists(f) else cv2.imread(f"{O}/ct_{d:+03d}.jpg",0); i=cv2.imread(f"{O}/depth_{d:+03d}.png",0); H=max(230,int(max(h,w)/.00864*.62)); r=int(np.clip(r,H,g.shape[0]-H)); c=int(np.clip(c,H,g.shape[1]-H)); q=np.s_[r-H:r+H,c-H:c+H]
    a=cv2.resize(g[q],(500,500),interpolation=cv2.INTER_CUBIC); j=cv2.resize(i[q],(500,500)); o=(a*.75).astype(np.uint8); cv2.drawContours(o,cv2.findContours((j>115).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0],-1,255,2); cv2.putText(o,f"{v} ink{d:+d} raw{e:+d} r{r} c{c}",(8,26),0,.7,255,2); T.append(cv2.copyMakeBorder(np.vstack([o,a]),0,8,0,4,cv2.BORDER_CONSTANT,value=255))
if T:
    T+=[T[0]*0]*(-len(T)%5); cv2.imwrite(f"{O}/both.jpg",np.vstack([np.hstack(T[j:j+5]) for j in range(0,len(T),5)]),[1,88])
