import sys; sys.path.insert(0,'/tmp/s/sr'); from ltrain import *; from labels import LAB; import torch
def load(ck): m=net(); m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)); m.eval(); return m
def norm(s,tag): a=cv2.imread(f'/tmp/ltr/{s}_{tag}.jpg',0).astype('f4')/255; sh=cv2.imread(f'/tmp/ltr/{s}_sharp.jpg',0); r=sh.shape[0]/a.shape[0]; ok=cv2.resize((sh>8).astype('u1'),(a.shape[1],a.shape[0]))>0; f=np.percentile(a[ok],2); return np.clip((a-f)/(1-f),0,1)*ok,r
def crops(p,cx,cy,zs=(.87,1.,1.15),d=(-3,0,3)):
    o=[]
    for z in zs:
        for dy in d:
            for dx in d: M=np.array([[1/z*1.,0,cx+dx-36/z],[0,1/z,cy+dy-36/z]],'f4'); o.append(cv2.warpAffine(p,M,(S_,S_),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=0))
    return np.stack(o)[:,None]
if __name__=='__main__':
    torch.set_num_threads(2); m=load(sys.argv[1]); H0=float(sys.argv[2]) if len(sys.argv)>2 else 1.; tot={}
    for tag in (sys.argv[3].split(',') if len(sys.argv)>3 else ('sharp','argus','r3','mix')):
        n=k1=k3=0; out=[]
        for s,(f,L_) in LAB.items():
            if tag=='sharp': a=cv2.imread(f'/tmp/ltr/{s}_argus.jpg',0); q=cv2.imread(f'/tmp/ltr/{s}_sharp.jpg',0).astype('f4')/255; r=q.shape[0]/a.shape[0]; p=cv2.resize(cv2.GaussianBlur(q,(0,0),1.5),(a.shape[1],a.shape[0]),interpolation=cv2.INTER_AREA); p=np.clip((p-.13)/.8,0,1)
            elif tag=='mix': p1,r=norm(s,'argus'); p2,_=norm(s,'r3'); g=lambda q:np.log(np.clip(q,.02,.98)/(1-np.clip(q,.02,.98))); p=1/(1+np.exp(-(g(p1)+g(p2))/2*1.2)); p=np.clip((p-.02)/.96,0,1)
            else: p,r=norm(s,tag)
            for c,x,y in L_:
                with torch.inference_mode(), torch.autocast('cpu',dtype=torch.bfloat16): z=torch.log_softmax(m(torch.from_numpy(crops(p,x*f/r,y*f/r))).float(),1).logsumexp(0).softmax(0).numpy()
                w=np.argsort(-z); n+=1; k1+=CL[w[0]]==c; k3+=c in [CL[i] for i in w[:3]]; out.append(f'{c}:{CL[w[0]]}{z[w[0]]:.2f}')
        print(tag,'first guess right %d of %d, in first three %d'%(k1,n,k3)); print('  ',' '.join(out))
