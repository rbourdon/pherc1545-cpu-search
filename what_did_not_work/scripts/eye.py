# known-text check of a finished scan: hits at the places named on the sharp picture, by band; needs OUT json
import sys,json; sys.path.insert(0,'/tmp/s/sr'); from ltest import norm,np; from labels import LAB
def go(out,s,thr):
    L=json.load(open(f'{out}/pg_{s}.json')); p,r=norm(s,'argus'); f,La=LAB[s]; P=[(c,x*f/r,y*f/r) for c,x,y in La]; R={}
    ok=wr=tw=un=0; seen=set()
    for v,c,y,x in L:
        if v<thr: continue
        d,k,i=min((np.hypot(x-a,y-b),k,i) for i,(k,a,b) in enumerate(P))
        if d>16: un+=1
        elif c==k: ok+=1; seen.add(i)
        elif c[0]=='~': tw+=1
        else: wr+=1; seen.add(i)
    return len(P),ok,wr,tw,un
for s in LAB:
    for t in (.6,.45,.3): print(s,'thr',t,'named %d: right %d wrong %d twin %d, unlabelled places %d'%go(sys.argv[1],s,t))
