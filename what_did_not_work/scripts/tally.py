import sys,json,glob; sys.path.insert(0,'/tmp/s/sr'); from ltrain import CL
T={c[1:] for c in CL if c[0]=='~'}
def tally(L):
    r=[]
    for lo,hi in ((.8,1.01),(.6,.8),(.45,.6),(.35,.45),(.25,.35)): q=[l for l in L if lo<=l[0]<hi]; r.append('%d/%d/%d'%(sum(l[1] in T for l in q),sum(l[1][0]=='~' for l in q),sum(l[1] not in T and l[1][0]!='~' for l in q)))
    return '  '.join('%9s'%x for x in r)
if __name__=='__main__':
    print('letters with a twin / twins / letters without, by band .8+ .6 .45 .35 .25')
    for g in sys.argv[1:]:
        fs=sorted(glob.glob(g)); L=[l for f in fs for l in json.load(open(f))]; print('%-44s n %2d %s'%(g[-44:],len(fs),tally(L)))
