"""zoom.py DIR r0 r1 c0 c1 d1,d2,.. : single raw layers, large"""
import sys,numpy as np,cv2; W=sys.argv[1]; r0,r1,c0,c1=map(int,sys.argv[2:6]); D=[int(x) for x in sys.argv[6].split(",")]; S=np.load(W+"/stack.npy",mmap_mode="r"); m=S.shape[0]//2; T=[]; k=int(640/(c1-c0)*100)/100
for d in D:
    g=np.asarray(S[m-d,r0:r1,c0:c1]).astype("f4"); lo,hi=np.percentile(g,(.5,99.7)); g=cv2.resize((np.clip((g-lo)/(hi-lo),0,1)*255).astype(np.uint8),None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); cv2.putText(g,f"{d:+d}",(6,26),0,.9,255,2); T.append(g)
while len(T)%3: T.append(np.zeros_like(T[0]))
cv2.imwrite(W+"/zoom.jpg",np.vstack([np.hstack(T[i:i+3]) for i in range(0,len(T),3)]),[1,90])
