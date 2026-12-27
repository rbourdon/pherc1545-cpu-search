"""bright.py DIR DEPTHS [thr]: brightness of cracked areas against the papyrus around them (75th percentile ratio). 1.10 or more speaks against ink, anything lower says nothing (README). DIR from look.py"""
import sys,numpy as np,cv2; sys.path[:0]=["/tmp/vc/crack"]; _a=sys.argv; sys.argv=["eval","syn1"]; import eval as E; sys.argv=_a; from net import *; big=E.big; from scipy import ndimage as nd

S=np.load(sys.argv[1]+"/stack.npy",mmap_mode="r"); m=S.shape[0]//2; t=float(sys.argv[3]) if len(sys.argv)>3 else .3
for d in map(int,sys.argv[2].split(",")):
    z=m-d; q=cv2.resize(big(S,z),(S.shape[2],S.shape[1])); g=np.asarray(S[z]).astype("f4"); ok=(g>30)&(g<200); lab,n=nd.label(q>t); A=sorted([((lab==k).sum(),k) for k in range(1,n+1)],reverse=True)[:5]
    for a,k in A:
        if a<1500: continue
        b=lab==k; ring=(cv2.dilate(b.astype("u1"),np.ones((161,161)))>0)&(q<.1)&ok; r,c=nd.center_of_mass(b); print(d,"row",int(r),"col",int(c),"px",int(a),"ratio p75",round(float(np.percentile(g[b&ok],75)/np.percentile(g[ring],75)),3),"p90",round(float(np.percentile(g[b&ok],90)/np.percentile(g[ring],90)),3))
