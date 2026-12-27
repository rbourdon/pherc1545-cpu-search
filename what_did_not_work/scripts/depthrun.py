# argus read at many depths from both sides on known ink; AP of each. depthrun.py PIECE READER
import sys,os,io,contextlib,time,numpy as np
p,rd=sys.argv[1:3]; os.environ.setdefault('KIT','/mnt/project-files/vesuvius/kit'); sys.path.insert(0,'/mnt/project-files/vesuvius/extract')
with contextlib.redirect_stdout(io.StringIO()): import zoo,torch; net=zoo.load(rd)
torch.set_num_threads(4); v=np.load(f'/tmp/b/deep_{p}_old.npy'); print(v.shape,net.D,flush=True)
for s in eval(sys.argv[3]):
    for d in ('reverse','forward'):
        t=time.time()
        with torch.inference_mode(): q=zoo.logits(net,v,shift=s,reverse=d=='reverse')
        np.save(f'/tmp/b/deep/{p}_{rd}_{d}_{s}.npy',q.astype('f2'))
    print(s,'%.0f s'%(time.time()-t),flush=True)
