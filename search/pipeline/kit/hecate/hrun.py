# hrun.py MODEL(9.6um|2.4um) VOL.npy(layers,H,W at the model's spacing) OUT.png [--reverse] [--stride N] [--part i n]
# Tiled Hecate on CPU: same tiling, window and masking as the official hecate.py, on the faster bf16 network (hk/fast.py).
import sys,os,time,argparse,numpy as np,torch,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from fast import fast
ap=argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("vol"); ap.add_argument("out"); ap.add_argument("--reverse",action="store_true"); ap.add_argument("--stride",type=int); ap.add_argument("--part",type=int,nargs=2,default=(0,1)); ap.add_argument("--minfill",type=float,default=.3); a=ap.parse_args()
torch.set_num_threads(1); M=fast(f"/tmp/vc/hf/hecate/hecate_{a.model}.pth").to(torch.bfloat16); [c.to(memory_format=torch.channels_last_3d) for c in M.modules() if isinstance(c,torch.nn.Conv3d)]
V=np.load(a.vol,mmap_mode="r"); d,p,_=M.patch_size; L,h,w=V.shape; s=a.stride or p//2; z0=L//2-d//2; zs=slice(L-z0-d,L-z0) if a.reverse else slice(z0,z0+d)
ax=lambda n:list(range(0,max(0,n-p),s))+[max(0,n-p)]
win=np.hanning(p+1)[:p]; win=np.maximum(np.outer(win,win)/win.max()**2,.001).astype(np.float32); num=np.zeros((h,w),np.float32); den=num.copy(); B=8 if p==64 else 1
O=[(y,x) for y in ax(h) for x in ax(w)][a.part[0]::a.part[1]]; t=time.time(); n=0; buf=[]
def flush():
    raw=np.stack([b[2] for b in buf]); sup=torch.from_numpy(raw.any(1)); x=torch.from_numpy(raw.astype(np.float32)/M.divisor)[:,None]
    with torch.inference_mode(): q=(M(x.bfloat16().contiguous(memory_format=torch.channels_last_3d),sup[:,None,None].expand(-1,1,d,-1,-1)).float().sigmoid()[:,0]*sup).numpy()
    for (y,xx,_),r in zip(buf,q): ph,pw=min(p,h-y),min(p,w-xx); num[y:y+ph,xx:xx+pw]+=(r*win)[:ph,:pw]; den[y:y+ph,xx:xx+pw]+=win[:ph,:pw]
    buf.clear()
for y,x in O:
    r=np.asarray(V[zs,y:y+p,x:x+p]); r=r[::-1] if a.reverse else r
    if (r[d//2]>0).mean()<a.minfill: continue
    if r.shape!=(d,p,p): r=np.pad(r,((0,0),(0,p-r.shape[1]),(0,p-r.shape[2])))
    buf.append((y,x,r)); n+=1
    if len(buf)==B: flush()
if buf: flush()
if a.part[1]>1: np.savez(a.out,num=num,den=den)
else: cv2.imwrite(a.out,(num/np.maximum(den,1e-6)*255).round().clip(0,255).astype(np.uint8))
print(a.model,a.out,n,"patches",round(time.time()-t),"s",flush=True)
