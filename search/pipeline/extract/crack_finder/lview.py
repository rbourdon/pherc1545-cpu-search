"""lview.py DIR D1,D2,... [r0,r1,c0,c1]: raw layers (3 averaged) with crack score beside each"""
import sys; sys.path[:0]=["/tmp/vc/crack"]; A=sys.argv[1:]; sys.argv=["eval.py","syn1"]
import numpy as np,cv2; from fast import load,score
W=A[0]; S=np.load(W+"/stack.npy",mmap_mode="r"); m=S.shape[0]//2; D=[int(x) for x in A[1].split(",")]; R=[int(x) for x in A[2].split(",")] if len(A)>2 else [0,S.shape[1],0,S.shape[2]]; nets=[load("syn1"),load("near2")]; P=[]
for d in D:
    v=np.mean([x/3 for x in score(S,m-d,nets)],0) if 0 else score(S,m-d,nets); z=cv2.GaussianBlur(np.asarray(v[0],"f4"),(0,0),3); z=cv2.resize(z,(S.shape[2],S.shape[1]))[R[0]:R[1],R[2]:R[3]]
    g=np.asarray(S[m-d-1:m-d+2,R[0]:R[1],R[2]:R[3]]).astype("f4").mean(0); g-=cv2.GaussianBlur(g,(0,0),30); lo,hi=np.percentile(g,(1,99.6)); g=(np.clip((g-lo)/(hi-lo),0,1)*255).astype(np.uint8); z=(np.clip(z/.5,0,1)*255).astype(np.uint8); k=960/g.shape[1]; g,z=[cv2.resize(q,None,fx=k,fy=k,interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC) for q in(g,z)]; cv2.putText(g,f"{d:+d}",(6,26),0,.9,255,2); P.append(np.hstack([g,z]))
cv2.imwrite(W+"/view.jpg",np.vstack(P),[1,88])
