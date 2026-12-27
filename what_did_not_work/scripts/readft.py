# readft.py CKPT KEY PIECES : a taught argus-v3 on the PHerc0841 pieces, rebuilt layers
import sys,os,io,contextlib,numpy as np,time; sys.path.insert(0,'/mnt/project-files/vesuvius/extract'); os.environ.setdefault('KIT','/mnt/project-files/vesuvius/kit')
with contextlib.redirect_stdout(io.StringIO()): import zoo,torch
torch.set_num_threads(int(os.environ.get('THREADS',2)))
with contextlib.redirect_stdout(io.StringIO()): net=zoo.load('argus3',sys.argv[1])
for p in sys.argv[3].split(','):
    t=time.time(); v=np.load(f'/tmp/b/k841/{p}_newu8.npy')
    with torch.inference_mode(): q=zoo.logits(net,v,reverse=True)
    q=1/(1+np.exp(-q)); q[v[len(v)//2]==0]=0; np.save(f'/tmp/b/sh/{p}_argus3_{sys.argv[2]}_reverse.npy',q.astype('f2')); print(p,'%.0f s'%(time.time()-t),flush=True)
