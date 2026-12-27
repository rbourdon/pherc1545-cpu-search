import sys; sys.path.insert(0,'/tmp/s/sr'); from lscan import *; from ltest import norm; from labels import LAB
s=sys.argv[1]; z=np.load(f'/tmp/ltr/m/sc_{s}.npz'); L=peaks(z['ys'],z['xs'],z['acc'].astype('f4')); p,r=norm(s,'argus'); f,La=LAB[s]; P=[(c,x*f/r,y*f/r) for c,x,y in La]; sh=cv2.imread(f'/tmp/ltr/{s}_sharp.jpg',0); im=cv2.resize(sh,(p.shape[1],p.shape[0]),interpolation=cv2.INTER_AREA); T=[]
for v,c,y,x in L:
    if v<.35: break
    d=[(np.hypot(x-a,y-b),k) for k,a,b in P]; q=min(d); print('%.2f %-3s x %d y %d  label %s'%(v,c,x,y,q[1] if q[0]<16 else '-'))
    t=np.hstack([np.pad(g,40)[y+4:y+76,x+4:x+76] for g in ((p*255).astype('u1'),im)]); t=cv2.resize(t,None,fx=1.6,fy=1.6); cv2.putText(t,f'{c} {v:.2f}',(2,12),0,.45,255,1); T.append(np.pad(t,1,constant_values=160))
while len(T)%7: T.append(T[0]*0)
cv2.imwrite(f'/tmp/ltr/_pk_{s}.png',np.vstack([np.hstack(T[i:i+7]) for i in range(0,len(T),7)]))
