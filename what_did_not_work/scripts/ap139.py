import sys,numpy as np,cv2; cv2.setNumThreads(1)
t=cv2.imread('/tmp/r139/20250831000000_truth.png',0).astype('f4')/255
def ap(p,y):
    o=np.argsort(-p,kind='stable'); y=y[o]; tp=np.cumsum(y); pr=tp/np.arange(1,len(y)+1); r=tp/tp[-1]; return (pr*y).sum()/tp[-1], (r[pr>=.8].max() if (pr>=.8).any() else 0)
for f in sys.argv[1:]:
    q=cv2.imread(f,0).astype('f4'); h,w=q.shape; b=(0,0,0)
    if '-s' in sys.argv[0:1]: pass
    a=cv2.resize(q,(w//8,h//8),interpolation=cv2.INTER_AREA); T0=cv2.resize(t,(t.shape[1]//8,t.shape[0]//8),interpolation=cv2.INTER_AREA)
    r=cv2.matchTemplate(T0,a,cv2.TM_CCOEFF_NORMED); _,mx,_,(X,Y)=cv2.minMaxLoc(r); X*=8; Y*=8
    q=cv2.GaussianBlur(q,(0,0),3)[::4,::4]; T=t[Y:Y+h,X:X+w][::4,::4]; m=(T>.6)|(T<.25); print(f.split('/')[-1],q.shape,'best place %d %d fit %.2f'%(X,Y,mx),'AP %.3f found at 80%% right %.2f'%ap(q[m],(T[m]>.6).astype('f4')),'base %.2f'%(T[m]>.6).mean())
