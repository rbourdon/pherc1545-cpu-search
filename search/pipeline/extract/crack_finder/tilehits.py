"""tilehits.py OUT.jpg name#k ... : raw tile and score tile of chosen hits, large"""
import sys,cv2,numpy as np,glob
T=[]
for a in sys.argv[2:]:
    n,k=a.split("#"); k=int(k)-1; f=glob.glob(f"/tmp/vc/crack/out/{n}*.jpg")[0]; im=cv2.imread(f,0); t=im[(k//4)*1000:(k//4)*1000+500,(k%4)*500:(k%4)*500+500]; t=cv2.resize(t,(760,760),interpolation=cv2.INTER_CUBIC); cv2.putText(t,a[-30:],(6,750),0,.6,255,2); T.append(t)
while len(T)%3: T.append(np.zeros((760,760),np.uint8))
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[i:i+3]) for i in range(0,len(T),3)]),[1,90])
