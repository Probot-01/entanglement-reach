import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,numpy as np,loader,pick3 as P
from multiprocessing import Pool
sc=lambda o,W: sum(W[o[i],o[i+1]] for i in range(0,12,2))+sum(W[o[i+a],o[i+b]] for i in range(0,12,3) for a,b in((0,1),(0,2),(1,2)))
def order(W):
    best=(-1,None)
    for s in range(200):
        o=list(np.random.default_rng(s).permutation(12)); v=sc(o,W); go=True
        while go:
            go=False
            for i in range(12):
                for j in range(i):
                    q=o[:]; q[i],q[j]=q[j],q[i]; z=sc(q,W)
                    if z>v+1e-12: o,v,go=q,z,True
        best=max(best,(v,o),key=lambda t:t[0])
    return best[1]
if __name__=='__main__':
    with Pool(3) as p: R=p.map(P.run,[(n,s) for n in('flux','sap') for s in range(20)],1)
    A=json.load(open('PICKS.json'))
    for n in('flux','sap'):
        r=[x for x in R if x['name']==n]; v=[sum(x['pick']==k for x in r) for k in(1,2,3)]; W=np.mean([x['P'] for x in r],0); nm=loader.load(n)['names']; A[n]=dict(K=int(np.argmax(v))+1,votes=v,signal=float(np.mean([x['signal'] for x in r])),cv=np.mean([x['cv'] for x in r],0).tolist(),qubit_order=[nm[i] for i in order(W)]); print(n,A[n],flush=True)
    json.dump(A,open('PICKS.json','w'),indent=1)
