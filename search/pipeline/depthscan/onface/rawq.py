# rawv.py DIR r0 r1 c0 c1 OUT [scale] : raw layers -3,0,+3 (averaged over 2), ink outline and cracks for a window of an on-face result
import sys,numpy as np,cv2
W,r0,r1,c0,c1,out=sys.argv[1],*map(int,sys.argv[2:6]),sys.argv[6]; s=float(sys.argv[7]) if len(sys.argv)>7 else 2
R=np.load(W+'/raw.npy',mmap_mode='r'); K=np.load(W+'/cracks.npz'); I=np.load(W+'/ink.npz')['written'].astype('f4').max(0); q=np.s_[r0:r1,c0:c1]; P=np.load(W+'/surf.npz')['P']
i=cv2.resize(I[q],None,fx=s,fy=s); cs,_=cv2.findContours((i>.5).astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); T=[]
for d in (-3,0,3):
    a=R[16+d:19+d,r0:r1,c0:c1].astype('f4').mean(0); lo,hi=np.percentile(a,(1,99.6)); a=np.clip((a-lo)/(hi-lo),0,1)*255; b=cv2.cvtColor(cv2.resize(a.astype('u1'),None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    T.append(b); 
    if d==0: e=b.copy(); cv2.drawContours(e,cs,-1,(0,220,255),1); k=cv2.resize(K['0'][q].astype('f4'),None,fx=s,fy=s); e[...,2]=np.maximum(e[...,2],np.clip(k*255,0,255).astype('u1')); T.append(e)
h=T[0].shape[0]; sep=np.full((6,T[0].shape[1],3),255,'u1'); v=np.full((h,6,3),255,'u1'); im=np.vstack([np.hstack([T[0],v,T[1]]),np.full((6,T[0].shape[1]*2+6,3),255,'u1'),np.hstack([T[2],v,T[3]])]); 
for c in range(c0,c1,100): cv2.putText(im,str(int(P[(r0+r1)//2,c,0])),(int((c-c0)*s),12),0,.4,(0,255,0),1)
for k in range(2):
    for r in range(r0,r1,100): cv2.putText(im,str(int(P[r,(c0+c1)//2,2])),(0,int((r-r0)*s)+k*(h+6)+26),0,.4,(255,200,0),1)
cv2.imwrite(out,im,[cv2.IMWRITE_JPEG_QUALITY,90]); print(im.shape)
