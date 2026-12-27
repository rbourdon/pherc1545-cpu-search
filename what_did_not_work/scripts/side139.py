# is each lesson sheet lined up with its known letters, and which face is written? untaught argus-v3 on a 1152 px square, both ways
import sys,os,io,contextlib,numpy as np,cv2; sys.path.insert(0,'/mnt/project-files/vesuvius/extract'); os.environ.setdefault('KIT','/mnt/project-files/vesuvius/kit')
with contextlib.redirect_stdout(io.StringIO()): import zoo,torch
torch.set_num_threads(2); cv2.setNumThreads(1)
with contextlib.redirect_stdout(io.StringIO()): net=zoo.load('argus3',sys.argv[2] if len(sys.argv)>2 else None)
def ap(p,y): o=np.argsort(-p,kind='stable'); y=y[o]; tp=np.cumsum(y); pr=tp/np.arange(1,len(y)+1); return (pr*y).sum()/tp[-1]
for s in sys.argv[1].split(','):
    v=np.load(f'/tmp/r139/{s}_new.npy',mmap_mode='r')[:,500:1652,700:1852]; T=cv2.imread(f'/tmp/r139/{s}_truth.png',0).astype('f4')[500:1652,700:1852]/255; r=[]
    for rev in (True,False):
        with torch.inference_mode(): q=zoo.logits(net,np.ascontiguousarray(v),reverse=rev)
        q=cv2.GaussianBlur(q,(0,0),3); m=(T>.6)|(T<.25); best=max((np.corrcoef(np.roll(q,(dy,dx),(0,1))[64:-64:6,64:-64:6].ravel(),T[64:-64:6,64:-64:6].ravel())[0,1],dy,dx) for dy in range(-24,25,8) for dx in range(-24,25,8)); r.append('AP %.3f best shift corr %.2f at %d %d'%(ap(q[m][::9],(T[m][::9]>.6).astype('f4')),*best))
    print(s,'reverse',r[0],'| forward',r[1],flush=True)
