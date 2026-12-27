import sys; sys.path.insert(0,"/tmp/vc/crack"); from net import *; import time
mode,its,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); torch.set_num_threads(2); rng=np.random.default_rng(seed); torch.manual_seed(seed); H=112; G=160
V="/tmp/vc/spots/"; A=np.load(V+"abA/stack.npy",mmap_mode="r"); W=np.load(V+"whole039/stack.npy")
N=[W]+[np.load(V+p+"/stack.npy") for p in("PHerc1545_s004_z10863_y3094_x1932_1400_1320_10","PHerc1545_s000_z12940_y3516_x2011_1200_1200_6")]
def cut(S,z,r,c): return np.asarray(S[z-K//2:z+K//2+1,r-G//2:r+G//2,c-G//2:c+G//2]).astype("f4")
def neg():
    while True:
        i=0 if rng.random()<.7 else int(rng.integers(1,3)); S=N[i]; z=int(rng.integers(K//2,S.shape[0]-K//2)); r=int(rng.integers(G//2,S.shape[1]-G//2)); c=int(rng.integers(G//2,S.shape[2]-G//2))
        if i==0 and 950<r<1580 and c<1480: continue                       # both marks, the bar and the left-edge residue, at every depth
        x=cut(S,z,r,c)
        if (x[K//2]>30).mean()>.75: return x,np.zeros((G,G),"f4"),np.ones((G,G),"f4")
import json
TL=json.load(open(V+"abA/tiles/key.json")); SC=json.load(open(V+"abA/tiles/scores.json")); BL=[TL[int(k)-1] for k,v in SC.items() if v==0 and int(k) not in (2,4,38,40,50,53,60,66,91,92,99)]
def near():
    """same sheet, same place: blank tiles at the crack depth, or the marks themselves at depths where no crack shows"""
    if rng.random()<.6: r,c=BL[int(rng.integers(len(BL)))]; r+=65; c+=65; d=int(rng.integers(-1,9)); h=60
    else: r=int(rng.integers(400,680)); c=int(rng.integers(460,900)); d=int(rng.choice([*range(-24,-7),*range(14,25)])); h=80
    r,c=int(np.clip(r,G//2,1300-G//2)),int(np.clip(c,G//2,1300-G//2)); w=np.zeros((G,G),"f4"); w[G//2-h:G//2+h,G//2-h:G//2+h]=1; return cut(A,30-d,r,c),np.zeros((G,G),"f4"),w
def syn():
    x,y,_=neg(); c,m=cracknet(rng,G); zc=K//2+rng.normal(0,1.2)+0*x[0]; und=cv2.GaussianBlur(rng.normal(size=(G,G)).astype("f4"),(0,0),14)*14*rng.uniform(.3,1.4); zc=zc+und; s=rng.uniform(1.0,2.4); amp=rng.uniform(28,100)
    for k in range(K): x[k]-=amp*c*np.exp(-(k-zc)**2/2/s**2)
    v=cv2.GaussianBlur((c>.25).astype("f4"),(0,0),6)>.06; near=(np.abs(K//2-zc)<s*1.3); y=(v&near).astype("f4"); return np.clip(x,0,255),y,((v&near)|(m==0)).astype("f4")
def real():
    r0,r1,c0,c1,d0,d1=BOX[int(rng.integers(len(BOX)))]; d=int(rng.integers(d0,d1+1)); r=int(np.clip(rng.uniform(r0,r1),G//2,1300-G//2)); c=int(np.clip(rng.uniform(c0,c1),G//2,1300-G//2)); x=cut(A,30-d,r,c); y=np.zeros((G,G),"f4"); w=np.zeros((G,G),"f4")
    for a0,a1,b0,b1,e0,e1 in BOX:
        if e0<=d<=e1: q=(max(0,a0-r+G//2),max(0,a1-r+G//2),max(0,b0-c+G//2),max(0,b1-c+G//2)); y[q[0]:q[1],q[2]:q[3]]=1; w[q[0]:q[1],q[2]:q[3]]=1
    return x,y,w
def aug(x,y,w):
    a=rng.uniform(0,360) if rng.random()<.5 else 90*int(rng.integers(4))+rng.normal(0,6); M=cv2.getRotationMatrix2D((G/2-.5,G/2-.5),a,rng.uniform(.88,1.15)); M[:,2]+=(H-G)/2; f=lambda q,i=cv2.INTER_LINEAR:cv2.warpAffine(q,M,(H,H),flags=i,borderMode=cv2.BORDER_REFLECT)
    x=np.stack([f(k) for k in x]); y=f(y,cv2.INTER_NEAREST); w=f(w,cv2.INTER_NEAREST)
    if rng.random()<.5: x=x[:,:,::-1]; y=y[:,::-1]; w=w[:,::-1]
    if rng.random()<.5: x=x[::-1]
    x=x*rng.uniform(.8,1.25)+rng.normal(0,rng.uniform(0,5),x.shape); return x.astype("f4").copy(),y.copy(),w.copy()
net=Net().to(memory_format=torch.channels_last); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3); sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,its); t=time.time(); L=[]
P=(.25,.58,.83) if mode!="syn" else (.5,.5,.5)
for it in range(its):
    B=[]
    for _ in range(12):
        u=rng.random(); B.append(aug(*(syn() if u<P[0] else real() if u<P[1] else near() if u<P[2] else neg())))
    x,y,w=(torch.from_numpy(np.stack(q)) for q in zip(*B)); 
    with torch.autocast('cpu',dtype=torch.bfloat16): o=net(norm(x).to(memory_format=torch.channels_last))[:,0].float()
    y=F.avg_pool2d(y[:,None],4)[:,0]; w=(F.avg_pool2d(w[:,None],4)[:,0]>.9).float(); l=F.binary_cross_entropy_with_logits(o,(y>.5).float(),reduction="none",pos_weight=torch.tensor(1.)); l=(l*w).sum()/w.sum().clamp(min=1)
    opt.zero_grad(); l.backward(); opt.step(); sch.step(); L.append(l.item())
    if (it+1)%100==0: print(it+1,round(float(np.mean(L[-100:])),4),round(time.time()-t),"s",flush=True); torch.save(net.state_dict(),f"/tmp/vc/crack/{mode}{seed}.pt")
