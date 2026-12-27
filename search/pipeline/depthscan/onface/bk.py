import sys,numpy as np,cv2; from scipy.ndimage import label
W=sys.argv[1]; z=np.load(W+'/ink.npz'); P=np.load(W+'/surf.npz')['P']; b=z['back'].astype('f4'); f=z['written'].astype('f4').max(0)
for n,a in (('written',f),('back',b)):
    L,k=label(a>.5); s=np.bincount(L.ravel())[1:]/107**2; o=np.argsort(-s)[:8]; print(n,'max',a.max().round(2),[(round(float(s[i]),1),*P[L==i+1].mean(0).astype(int).tolist()) for i in o if s[i]>.3])
cv2.imwrite(W+'/fb.jpg',255-(np.hstack([f,b])[::2,::2]*255).clip(0,255).astype('u1'))
