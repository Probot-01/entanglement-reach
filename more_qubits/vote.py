"""input rule on the simulated training sets of 8 or 12 qubits (random rows, five folds, one standard error over rows)"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys; sys.path.insert(0,'/root/r1')
import numpy as np,sim6 as E,pick3 as P
from multiprocessing import Pool
LAM=(.01,.1,1.,10.,100.); P.LAM=LAM
def one(a):
    f,k,n,r=a; d=E.data(f,k,n,r,20261230); X,y=d['X'],d['Y']; X=(X-X.mean(0))/X.std(0); F,S,_=P.feats(X[:,None]); fo=np.random.default_rng([r,9]).permutation(n)%5; B=[]
    for q in S:
        e=np.zeros((5,n))
        for h in range(5):
            t=fo!=h
            for i,p in enumerate(P.path(F[t][:,:q],y[t],F[~t][:,:q])): e[i,~t]=(p-y[~t])**2
        B.append(e[int(e.mean(1).argmin())])
    i=int(np.argmin([b.mean() for b in B])); return a,next(j+1 for j in range(3) if j==i or (B[j]-B[i]).mean()<=(B[j]-B[i]).std(ddof=1)/np.sqrt(n))
if __name__=='__main__':
    K=(1,2) if E.N==8 else (1,2,3); J=[(f,k,n,r) for f in('copy','rough') for k in K for n in(400,1600) for r in range(E.R)]
    with Pool(2) as p: R=p.map(one,J,2)
    print(E.N,'qubits: correct',sum(a[1]==b for a,b in R),'of',len(R)); import collections; print(collections.Counter((a[1],a[2],b) for a,b in R))
