import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
K=9
class Net(nn.Module):
    def __init__(s,w=16):
        super().__init__(); c=lambda a,b,d=1:nn.Sequential(nn.Conv2d(a,b,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(b),nn.ReLU(True))
        s.f=nn.Sequential(c(K,w),c(w,w),nn.MaxPool2d(2),c(w,2*w),c(2*w,2*w),nn.MaxPool2d(2),c(2*w,3*w),c(3*w,3*w,2),c(3*w,3*w,3),nn.Conv2d(3*w,1,1))
    def forward(s,x): return s.f(x)
def norm(x):
    """x (B,K,H,W) float grey values: remove slow shading, divide by the local spread"""
    m=F.avg_pool2d(x.mean(1,keepdim=True),31,1,15,count_include_pad=False); v=F.avg_pool2d(((x-m)**2).mean(1,keepdim=True),31,1,15,count_include_pad=False); return ((x-m)/(v.sqrt()+6)).clamp(-4,4)
# rough outlines of the crack nets I marked by eye on the pi sheet, abA pixels: r0,r1,c0,c1,depth range
BOX=[(400,450,575,650,-1,3),(465,505,610,635,-1,3),(545,625,455,540,-1,3),(565,590,605,645,-1,3),(605,625,625,650,-1,3),(415,500,585,645,2,6),(585,625,595,650,2,6),(630,690,605,660,2,6),
(405,425,720,775,2,5),(430,450,730,775,2,5),(478,500,765,800,2,5),(478,505,805,860,2,5),(495,540,730,775,2,5),(645,665,745,795,2,5),(565,650,850,905,1,6),(445,495,730,770,5,8),(470,490,765,800,5,8),(465,490,805,850,5,8),(455,485,870,905,5,8),(515,550,735,760,5,8),(600,660,875,915,5,8)]
def cracknet(rng,n):
    """a drawn crack net inside a stroke-shaped area: returns darkness (0..1) and area mask, n x n"""
    p=rng.uniform(.25*n,.75*n,2); a=rng.uniform(0,np.pi); q=p+np.array([np.sin(a),np.cos(a)])*rng.uniform(20,n); m=np.zeros((n,n),np.uint8); th=int(rng.uniform(28,75)); cv2.line(m,tuple(int(v) for v in p[::-1]),tuple(int(v) for v in q[::-1]),1,th)
    y,x=np.mgrid[:n,:n].astype("f4"); w=lambda s,g:cv2.GaussianBlur(rng.normal(size=(n,n)).astype("f4"),(0,0),s)*s*g; x2=x+w(5,3.5); y2=y+w(5,3.5); sp=rng.uniform(8,28); k=int((1.2*n/sp)**2); P=rng.uniform(-.1*n,1.1*n,(k,2)).astype('f4'); D=np.sqrt((x2[None]-P[:,0,None,None])**2+(y2[None]-P[:,1,None,None])**2); D.partition(1,axis=0); e=D[1]-D[0]
    c=np.clip(1.4-e/rng.uniform(.9,2.0),0,1); g=w(9,1.0); g=(g-g.mean())/(g.std()+1e-6); keep=1/(1+np.exp(-(g-rng.uniform(-.9,.35))*4)); c=c*keep; c=cv2.GaussianBlur(c,(0,0),rng.uniform(.45,.9)); return c*cv2.GaussianBlur(m.astype("f4"),(0,0),1.5),m
