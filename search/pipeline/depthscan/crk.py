"""crk.py STACK.npy SCAN_DIR [UM]: crack finder (extract/crack_finder syn1 + near2) on the levelled stack of a depth scan at depths -48..48 step 3,
then every letter-size ink mark of the scan ranked by the crack score inside it minus a ring round it (the 483 thread's both.py, any pixel size).
Writes SCAN_DIR/cracks.npy (33 depths, quarter size, x10), cracks.json (largest crack areas), both.txt, both.jpg (top 15: outline on the raw layer, and bare)."""
import sys,os,json,glob,time
st,O=sys.argv[1:3]; um=float(sys.argv[3]) if len(sys.argv)>3 else 9.362; sys.argv=["scan2.py","/tmp/vc/sw3/crk","1"]; sys.path[:0]=["/tmp/vc/crack"]; os.chdir("/tmp/vc/crack")
import numpy as np,cv2,scan2 as Q
t=time.time(); S=np.load(st,mmap_mode="r"); nm=os.path.basename(O.rstrip("/")); D=list(range(-48,49,3)); import shutil
if not os.path.exists(f"/tmp/vc/sw3/crk/{nm}.npy"): B,cm=Q.one(S,nm,D); json.dump(dict(hits=B[:24],grain_fibre_bright=Q.EX[:24]),open(f"{O}/cracks.json","w"))
Z=np.load(f"/tmp/vc/sw3/crk/{nm}.npy"); shutil.copyfile(f"/tmp/vc/sw3/crk/{nm}.npy",f"{O}/cracks.npy")
Z=Z.astype("f4")/10; D=[d for d in D if 4<=S.shape[0]//2-d<S.shape[0]-4]; L=[]; mm=um/1000
for f in sorted(glob.glob(f"{O}/depth_*.png")):
    d=int(os.path.basename(f)[6:9]); g=cv2.GaussianBlur(cv2.imread(f,0),(0,0),4); n,lab,stt,ce=cv2.connectedComponentsWithStats((g>115).astype(np.uint8))
    for i in range(1,n):
        x,y,w,h,a=stt[i]
        if not 130<=max(w,h)<=800: continue
        p=80; r0,c0=max(0,y-p),max(0,x-p); m=(lab[r0:y+h+p,c0:x+w+p]==i).astype(np.uint8); q=lambda u:cv2.resize(u,(u.shape[1]//4,u.shape[0]//4),interpolation=cv2.INTER_AREA)
        mq=q(m*255)>127; ring=(q(cv2.dilate(m,np.ones((121,121),np.uint8))*255)>127)&~(q(cv2.dilate(m,np.ones((31,31),np.uint8))*255)>127); best=(-9,0)
        for k,dd in enumerate(D):
            if abs(dd-d)<=6:
                z=Z[k][r0//4:r0//4+mq.shape[0],c0//4:c0//4+mq.shape[1]]; mq2,r2=mq[:z.shape[0],:z.shape[1]],ring[:z.shape[0],:z.shape[1]]
                if mq2.sum()<20 or r2.sum()<20: continue
                best=max(best,(float(z[mq2].mean()-z[r2].mean()),dd))
        L.append((round(best[0],2),best[1],d,int(y+h//2),int(x+w//2),round(h*mm,1),round(w*mm,1)))
L.sort(reverse=True); open(f"{O}/both.txt","w").write("crack contrast, crack depth, ink depth, row, col, height mm, width mm\n"+"\n".join(map(str,L))); T=[]
for v,dd,d,r,c,h,w in L[:15]:
    k=S.shape[0]//2-dd; g=np.asarray(S[k-1:k+2]).astype("f4").mean(0); i=cv2.imread(f"{O}/depth_{d:+03d}.png",0); H=max(230,int(max(h,w)/mm*.62)); r=int(np.clip(r,H,g.shape[0]-H)); c=int(np.clip(c,H,g.shape[1]-H)); q=np.s_[r-H:r+H,c-H:c+H]
    a=g[q]; a=a-cv2.GaussianBlur(a,(0,0),30); lo,hi=np.percentile(a,(1,99.6)); a=cv2.resize((np.clip((a-lo)/max(hi-lo,1),0,1)*255).astype(np.uint8),(500,500),interpolation=cv2.INTER_CUBIC); j=cv2.resize(i[q],(500,500)); o=(a*.75).astype(np.uint8)
    cv2.drawContours(o,cv2.findContours((j>115).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0],-1,255,2); cv2.putText(o,f"{v} ink{d:+d} raw{dd:+d} r{r} c{c}",(8,26),0,.7,255,2); T.append(cv2.copyMakeBorder(np.vstack([o,a,j]),0,8,0,4,cv2.BORDER_CONSTANT,value=255))
if T:
    T+=[T[0]*0]*(-len(T)%5); cv2.imwrite(f"{O}/both.jpg",np.vstack([np.hstack(T[j:j+5]) for j in range(0,len(T),5)]),[1,88])
print(nm,len(L),"marks",round(time.time()-t),"s top",L[:8],flush=True)
