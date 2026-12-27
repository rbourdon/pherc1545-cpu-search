import sys,numpy as np,cv2; W=sys.argv[1]; r0,r1,c0,c1=map(int,sys.argv[2:6]); S=np.load(W+"/stack.npy",mmap_mode="r"); m=S.shape[0]//2; T=[]; k=1900/(c1-c0)
for d in [int(x) for x in sys.argv[6].split(",")]:
    g=np.asarray(S[m-d,r0:r1,c0:c1]).astype("f4"); lo,hi=np.percentile(g,(.5,99.7)); g=cv2.resize((np.clip((g-lo)/(hi-lo),0,1)*255).astype(np.uint8),None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); cv2.putText(g,f"{d:+d}",(6,30),0,1,255,2); T.append(g)
cv2.imwrite(W+"/strip.jpg",np.vstack(T),[1,90])
