"""Does the group-wise version of the K-picking rule work on data already opened (experiments 1 and 2)? No gate is trained; nothing from experiment 3 is read."""
import numpy as np,pandas as pd,exp1 as E,exp2 as X
from multiprocessing import Pool
def rule_g(XX,Y,g):
    F,S,T=X.feats(XX,3); u=np.unique(g); nf=min(5,len(u)); fo=pd.Series(np.random.default_rng(0).permutation(len(u))%nf,u).loc[g].values; best=[]
    for j in (1,2,3):
        G=F[:,:S[j]]; r=[]
        for l in X.LAM:
            e=np.zeros(len(Y))
            for h in range(nf): a=fo!=h; e[~a]=(G[~a]@X.ridge(G[a],Y[a],l)-Y[~a])**2
            r.append(pd.Series(e).groupby(g).mean().values)
        best.append(min(r,key=lambda v:v.mean()))
    i=int(np.argmin([b.mean() for b in best]))
    return next(j+1 for j in range(3) if j==i or (best[j]-best[i]).mean()<=(best[j]-best[i]).std(ddof=1)/np.sqrt(len(u)))
def a(j): f,k,n,r=j; D=E.data(f,k,n,r,20261224); return f,k,n,rule_g(D['X'],D['Y'],np.arange(n)%20)
def b(j):
    d,f,s=j; T,V,Q=X.split(d,1600,f,s); z=((T[X.IN]-T[X.IN].mean())/T[X.IN].std()).values; y=((T['loss']-T['loss'].mean())/T['loss'].std()).values; return rule_g(z,y,T.group.values)
if __name__=="__main__":
    with Pool(4) as p:
        q=pd.DataFrame(p.map(a,[(f,k,n,r) for f in('copy','rough') for k in(1,2,3) for n in(400,1600) for r in range(10)]),columns=['f','k','n','pick']); print(pd.crosstab([q.f,q.n,q.k],q.pick))
        d=X.load(); print('experiment 2 picks',pd.Series(p.map(b,[(d,f,s) for f in range(9) for s in range(3)])).value_counts().to_dict())
    D=pd.concat(pd.read_csv(f'main2/{n}_{k}_{t}.csv') for n in(400,1600) for k in(2,6) for t in(0,1,2)); m=D.loc[D.groupby(['n','kind','f','s','g']).val.idxmin()]; w=np.log(m.pivot_table(index=['n','f','s','g'],columns='kind',values='mse')); v=(w[2]-w[6]).groupby('g').mean(); print('SD over groups of log ratio',v.std()); 
    for a_,b_ in ((12,50),(12,45),(19,50)): print(a_,b_,'smallest error cut found 8 times in 10: %.1f%%'%(100*(1-np.exp(-2.8*.5*np.sqrt(v.var()/a_+v.var()/b_)))))
