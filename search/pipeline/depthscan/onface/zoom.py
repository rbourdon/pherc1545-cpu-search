# zoom.py DIR r0 r1 c0 c1 OUT : ink | cracks max | back, one window at 2x
import sys,numpy as np,cv2
W=sys.argv[1]+'/'; r0,r1,c0,c1=map(int,sys.argv[2:6]); q=np.s_[r0:r1,c0:c1]; I=np.load(W+'ink.npz'); K=np.load(W+'cracks.npz'); P=np.load(W+'surf.npz')['P'][q]; ink=I['written'].astype('f4').max(0)[q]; bk=I['back'].astype('f4')[q]; k=np.max([K[d].astype('f4')[q] for d in ('-3','0','3')],0)
pap=np.array([214,232,240],'f4'); ic=np.array([28,24,30],'f4'); f=lambda a,o=1:(lambda al:pap*(1-al)+ic*al)(np.clip((a-.15)/.6,0,1)[...,None]*o); kk=np.clip((k-.14)/.45,0,1)[...,None]; b=f(ink,.4); ims=[f(ink),b*(1-kk)+np.array([30,60,215],'f4')*kk,f(bk)]
o=[]
for im in ims:
    im=cv2.resize(np.uint8(im),None,fx=1.6,fy=1.6,interpolation=cv2.INTER_AREA)
    for c in range(0,c1-c0,100): cv2.putText(im,str(int(P[0,c,0])),(int(c*1.6),12),0,.4,(200,90,0),1)
    for r in range(50,r1-r0,100): cv2.putText(im,str(int(P[r,0,2])),(0,int(r*1.6)),0,.4,(200,90,0),1)
    o+=[im,np.zeros((im.shape[0],5,3),'u1')]
cv2.imwrite(sys.argv[6],np.hstack(o[:-1]),[1,90])
