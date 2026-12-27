# scanall.py CK OUTDIR CORE N FILES... : peaks of every picture, written without printing any letter name
import sys,json,os; sys.path.insert(0,'/tmp/s/sr'); from lscan import *; from ltest import load
if __name__=='__main__':
    ck,out,i,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); fs=sys.argv[5:]; fs.sort(key=lambda f:-os.path.getsize(f)); torch.set_num_threads(1); m=load(ck).to(memory_format=torch.channels_last); os.makedirs(out,exist_ok=True)
    for f in fs[i::n]:
        p=np.load(f)
        if min(p.shape)<50: p=np.pad(p,30,constant_values=-1)
        ys,xs,a=scan(m,p); L=peaks(ys,xs,a); np.savez(f'{out}/{os.path.basename(f)[:-4]}.npz',ys=ys,xs=xs,acc=a.astype('f2')); json.dump(L,open(f'{out}/{os.path.basename(f)[:-4]}.json','w'))
