"""input rule, entry check, order of the inputs and random-fold votes on the training rivers (pick3.py unchanged; pick5's choice of order)"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,itertools,numpy as np,loader,pick3 as P
from pick5 import score
from multiprocessing import Pool
def rnd(s):
    D=P.load('river'); I,_,_=P.repeat(D,'river',s); X=D['X'][I]; y=D['y'][I]; X=(X-X.mean((0,1)))/(X.std((0,1))+1e-9); F,S,T=P.feats(X); g=np.arange(len(y)); fo=np.random.default_rng([s,9]).permutation(len(y))%5; B=[]
    for q in S:
        E=np.zeros((len(P.LAM),len(y)))
        for h in range(5):
            a=fo!=h
            for i,p in enumerate(P.path(F[a][:,:q],y[a],F[~a][:,:q])): E[i,~a]=(p-y[~a])**2
        B.append(E[int(E.mean(1).argmin())])
    i=int(np.argmin([b.mean() for b in B])); return next(j+1 for j in range(3) if j==i or (B[j]-B[i]).mean()<=(B[j]-B[i]).std(ddof=1)/np.sqrt(len(y))),[float(b.mean()/y.var()) for b in B]
if __name__=='__main__':
    with Pool(4) as p: R=p.map(P.run,[('river',s) for s in range(20)],1); Q=p.map(rnd,range(20),1)
    v=[sum(x['pick']==k for x in R) for k in(1,2,3)]; W=np.mean([x['P'] for x in R],0); s=float(np.mean([x['signal'] for x in R])); w=[sum(q[0]==k for q in Q) for k in(1,2,3)]
    o=dict(K=int(np.argmax(v))+1,votes_K1_K2_K3=v,signal=s,passes=s>=.05,qubit_order=[loader.FV[i] for i in max(itertools.permutations(range(6)),key=lambda o:score(o,W))],random_folds_votes=w,cv=np.mean([x['cv'] for x in R],0).tolist(),cv_random=np.mean([q[1] for q in Q],0).tolist())
    json.dump(dict(o,raw=R),open('river_pick_raw.json','w')); A=json.load(open('PICKS.json')); A['river']=o; json.dump(A,open('PICKS.json','w'),indent=1); print(o)
