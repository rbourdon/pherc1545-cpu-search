import sys; sys.path.insert(0,"/tmp/vc/crack"); from net import *
torch.set_num_threads(1)
def load(m): n=Net(); n.load_state_dict(torch.load(f"/tmp/vc/crack/{m}.pt",weights_only=True)); return n.eval().to(memory_format=torch.channels_last)
def fnorm(x):
    """same numbers as net.norm, with a running-sum box filter"""
    H,W=x.shape[1:]; b=lambda a:cv2.blur(a,(31,31),borderType=cv2.BORDER_CONSTANT); w=b(np.ones((H,W),"f4")); m=b(x.mean(0))/w; y=x-m; v=b((y*y).mean(0))/w; y/=np.sqrt(np.maximum(v,0))+6; return np.clip(y,-4,4,out=y)
def score(S,z,nets,T=640,p=64):
    """list of (H/4,W/4) crack scores, one per net, at stack index z"""
    x=fnorm(np.asarray(S[z-K//2:z+K//2+1]).astype("f4")); H,W=x.shape[1:]; O=[np.zeros((H//4,W//4),"f4") for _ in nets]
    with torch.inference_mode(), torch.autocast("cpu",dtype=torch.bfloat16):
        for r in range(0,H,T):
            for c in range(0,W,T):
                r0,c0=max(0,r-p),max(0,c-p); r1,c1=min(H,r+T+p),min(W,c+T+p); r1-=(r1-r0)%4; c1-=(c1-c0)%4; a,b=(r-r0)//4,(c-c0)//4; t=torch.from_numpy(x[None,:,r0:r1,c0:c1].copy()).to(memory_format=torch.channels_last)
                if float((x[4,r:r+T,c:c+T]!=0).mean())<.02: continue
                for o,n in zip(O,nets):
                    q=torch.sigmoid(n(t).float())[0,0].numpy(); h=min(T//4,o.shape[0]-r//4,q.shape[0]-a); w=min(T//4,o.shape[1]-c//4,q.shape[1]-b)
                    if h>0 and w>0: o[r//4:r//4+h,c//4:c//4+w]=q[a:a+h,b:b+w]
    return O
if __name__=="__main__":
    import time; S=np.load("/tmp/vc/spots/p826/stack.npy",mmap_mode="r"); R=np.load("/tmp/vc/spots/p826/crack_syn1.npy"); N=[load("syn1"),load("near2")]; t=time.time(); q=score(S,30,N); print("two nets, one depth",round(time.time()-t,1),"s; largest difference from the slow version",round(float(abs(q[0]-R[4]).max()),4),"mean",float(abs(q[0]-R[4]).mean()))
