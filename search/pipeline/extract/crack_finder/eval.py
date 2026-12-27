"""Crack-net finder on the alpha/upsilon patch (never used in training) and on the pi sheet's 100 tiles. eval.py MODEL"""
import sys; sys.path.insert(0,"/tmp/vc/crack"); from net import *; import json; from scipy import stats
torch.set_num_threads(2); m=sys.argv[1]; net=Net(); net.load_state_dict(torch.load(f"/tmp/vc/crack/{m}.pt",weights_only=True)); net.eval()
def run(S,z):
    x=torch.from_numpy(np.asarray(S[z-K//2:z+K//2+1]).astype("f4"))[None]
    with torch.no_grad(), torch.autocast("cpu",dtype=torch.bfloat16): return torch.sigmoid(net(norm(x)).float())[0,0].numpy()
def big(S,z,T=640,p=64):
    H,W=S.shape[1:]; o=np.zeros((H//4,W//4),"f4")
    for r in range(0,H,T):
        for c in range(0,W,T):
            r0,c0=max(0,r-p),max(0,c-p); r1,c1=min(H,r+T+p),min(W,c+T+p); r1-=(r1-r0)%4; c1-=(c1-c0)%4; q=run(S[:,r0:r1,c0:c1],z); a,b=(r-r0)//4,(c-c0)//4; h=min(T//4,o.shape[0]-r//4,q.shape[0]-a); w=min(T//4,o.shape[1]-c//4,q.shape[1]-b); o[r//4:r//4+h,c//4:c//4+w]=q[a:a+h,b:b+w]
    return o
if __name__=="__main__":
    A=np.load("/tmp/vc/spots/abA/stack.npy"); T=json.load(open("/tmp/vc/spots/abA/tiles/key.json")); sc={int(k):v for k,v in json.load(open("/tmp/vc/spots/abA/tiles/scores.json")).items()}; bad={2,4,38,40,50,53,60,66,91,92,99}
    P=np.max([big(A,30-d) for d in(1,3,5)],0); tr={28,97,24,35,100,49,72}
    v={i:float(np.sort(P[r//4:(r+130)//4,c//4:(c+130)//4].ravel())[-60:].mean()) for i,(r,c) in enumerate(T,1) if i not in bad}; pos=[v[i] for i in tr]; res=[v[i] for i in (19,26,48,83)]; ne=[v[i] for i in v if sc[i]<3]
    print(m,"pi sheet: AUC marks vs blank tiles",round(stats.mannwhitneyu(pos,ne).statistic/len(pos)/len(ne),3),"marks",np.round(sorted(pos),2),"residue",np.round(res,2),"top blanks",np.round(sorted(ne)[-5:],2),flush=True)
    U=np.load("/tmp/vc/spots/PHerc1545_s001_z11306_y3329_x2238_755_1905_9/stack.npy"); Q=np.max([big(U,z) for z in(9,12,15,18)],0); np.save(f"/tmp/vc/crack/au_{m}.npy",Q)
    I=1/(1+np.exp(-np.load("/tmp/vc/spots/PHerc1545_s001_z11306_y3329_x2238_755_1905_9/argus3_0_00_written.npy").astype("f4"))); ok=cv2.resize((U[15]>30).astype("f4"),(350,350),interpolation=cv2.INTER_AREA)>.9
    s=cv2.resize(I,(350,350),interpolation=cv2.INTER_AREA); ink=(s>.6)&ok; bg=(s<.2)&ok; print(" alpha/upsilon patch: AUC ink pixels vs rest",round(stats.mannwhitneyu(Q[ink],Q[bg]).statistic/ink.sum()/bg.sum(),3),"mean",round(float(Q[ink].mean()),3),round(float(Q[bg].mean()),3),flush=True)
