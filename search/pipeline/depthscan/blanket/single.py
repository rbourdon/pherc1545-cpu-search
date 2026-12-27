# single.py X0 Z0 : marks that hold on ONE level only (dropped by the hit rule), cracked ones listed (after the 826 thread's V_sheet/single.py)
import json,glob,csv,numpy as np,sys,os
X0,Z0=int(sys.argv[1]),int(sys.argv[2]); t=f"{os.environ.get('SCROLL','PHerc1545')}_x{X0}_z{Z0}"; W='/tmp/vc/blanket/'+t; T={}
for f in glob.glob(W+'/ink/*.json'): T[int(f[-9:-5])]=json.load(open(f))
H=[r for r in csv.DictReader(open(f'/tmp/vc/repo/depthscan/blanket/out/{t}/hits.csv'))]
C=[dict(c,face=f) for k in T for f in 'bf' for c in T[k].get(f,[])]; print('cores >=1 mm2:',len(C))
new=[]
for c in C:
    x,y,z=c['cx']+X0,c['a'],c['cz']+Z0
    if any(abs(int(h['x'])-x)<120 and abs(int(h['z'])-z)<120 and abs(int(h['y'])-y)<50 for h in H): continue
    new.append((x,y,z,c['level'],c['face'],c['mm2'],c['w'],c['h'],c['other'],c['crack'],c['on']))
print('not near a listed hit:',len(new))
S=sorted([n for n in new if n[9]>=95 and n[10]>=.9 and n[8]<.5],key=lambda n:-n[5]); print('cracked, back weaker:',len(S))
with open(f'single_{X0}_{Z0}.csv','w') as o:
    o.write('x,y,z,level,face,core,w,h,other,crack,on\n')
    for n in S: o.write(','.join(map(str,n[:4]))+','+('smaller' if n[4]=='b' else 'larger')+','+','.join(map(str,n[5:]))+'\n')
for n in S[:60]: print(*[round(v,2) if isinstance(v,float) else v for v in n])
