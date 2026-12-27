# is each lesson sheet lined up with its known letters, and which face is written? untaught argus-v3 on a 1152 px square, both ways
import sys,os,io,contextlib,numpy as np,cv2; sys.path.insert(0,'/mnt/project-files/vesuvius/extract'); os.environ.setdefault('KIT','/mnt/project-files/vesuvius/kit')
with contextlib.redirect_stdout(io.StringIO()): import zoo,torch
torch.set_num_threads(1); cv2.setNumThreads(1)
with contextlib.redirect_stdout(io.StringIO()): net=zoo.load('argus3',sys.argv[2] if len(sys.argv)>2 else None)
def ap(p,y): o=np.argsort(-p,kind='stable'); y=y[o]; tp=np.cumsum(y); pr=tp/np.arange(1,len(y)+1); return (pr*y).sum()/tp[-1]
v=np.load('/tmp/r139/c_new.npy'); T=cv2.imread('/tmp/r139/20250831000000_truth.png',0).astype('f4')[:v.shape[1],:v.shape[2]]/255
with torch.inference_mode(): q=zoo.logits(net,v,reverse=True)
m=(T>.6)|(T<.25)
def ap2(p,y): o=np.argsort(-p,kind='stable'); y=y[o]; tp=np.cumsum(y); pr=tp/np.arange(1,len(y)+1); return (pr*y).sum()/tp[-1],(tp[pr>=.8][-1] if (pr[1000:]>=.8).any() else 0)/tp[-1]
np.save('/tmp/r139/q_%s.npy'%sys.argv[1],q.astype('f2')); print(sys.argv[1],'0139 fifth sheet AP %.3f found %.2f'%ap2(q[m][::9],(T[m][::9]>.6).astype('f4')))
