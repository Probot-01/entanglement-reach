"""Design check on CY-Bench MAIZE, pilot countries opened in Part 1. Ridge only; no gate trained, no wheat read."""
import numpy as np,pandas as pd,itertools
from multiprocessing import Pool
d=pd.read_csv('../part1/final/rows_pilot_countries.csv'); V=['ndvi','fpar','temp','water']; d=d.dropna()
X0=np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in V],-1); C=sorted(d.cc.unique())
def feats(Z):
    o=[];n=[]
    for k in(1,2,3):
        for S in itertools.combinations_with_replacement(range(4),k):
            if len(set(S))==k or k<3: o.append(np.prod(Z[:,:,S],-1))
        n.append(sum(q.shape[1] for q in o))
    return np.concatenate(o,1),n
def fit(F,y,l): m,s=F.mean(0),F.std(0)+1e-9; G=(F-m)/s; b=np.linalg.solve(G.T@G+l*np.eye(G.shape[1]),G.T@(y-y.mean())); return lambda Q:np.clip((Q-m)/s,-8,8)@b+y.mean()
L=[10,100,1e3,1e4]
def job(a):
    n,s,tg,gr=a; r=np.random.default_rng(s); te=r.choice(C,2,replace=False); tr=[c for c in C if c not in te]; I=np.concatenate([r.permutation(np.where(d.cc==c)[0])[:n//len(tr)] for c in tr]); m,sd=X0[I].mean((0,1)),X0[I].std((0,1)); F,S=feats(np.clip((X0-m)/sd,-4,4))
    y=(d.r if tg=='r' else d.y).values.astype(float); y=np.clip(y,*np.quantile(y[I],[.005,.995])) if tg=='r' else y; g=d.cc.values if gr=='country' else (d.adm_id.str[:4]+d.cc).values; u=np.unique(g[I]); fo=pd.Series(r.permutation(len(u))%5,u); f=fo.loc[g[I]].values; B=[];M=[]
    for j in range(3):
        best=None
        for l in L:
            e=np.zeros(len(I))
            for h in range(5):
                k=f!=h
                if k.all(): continue
                e[~k]=(fit(F[I][k][:,:S[j]],y[I][k],l)(F[I][~k][:,:S[j]])-y[I][~k])**2
            q=pd.Series(e).groupby(g[I]).mean().values
            if best is None or q.mean()<best[0].mean(): best=(q,l)
        B.append(best[0]); M.append(fit(F[I][:,:S[j]],y[I],best[1]))
    i=int(np.argmin([b.mean() for b in B])); pick=next(j+1 for j in range(3) if j==i or (B[j]-B[i]).mean()<=(B[j]-B[i]).std(ddof=1)/len(u)**.5); o=[]
    for c in te:
        w=np.where(d.cc==c)[0][:3000]; E=[((np.clip(p(F[w][:,:S[j]]),y[I].min(),y[I].max())-y[w])**2).mean() for j,p in enumerate(M)]; v=((y[w]-y[I].mean())**2).mean(); o.append((n,tg,gr,pick,len(u),1-E[0]/v,1-E[1]/v,1-E[2]/v,np.log(E[0]/E[2])))
    return o
if __name__=='__main__':
    print(d.groupby('cc').agg(n=('y','size'),prev=('y','mean'),reg=('adm_id','nunique'),reg4=('adm_id',lambda x:x.str[:4].nunique())).T.to_string())
    with Pool(4) as p: q=pd.DataFrame(sum(p.map(job,[(n,s,t,g) for n in(400,1600) for s in range(12) for t in('y','r') for g in('country','region')]),[]),columns='n target groups pick ngroups skill1 skill2 skill3 log13'.split())
    print(q.groupby(['n','target','groups']).agg(p1=('pick',lambda x:(x==1).mean()),p2=('pick',lambda x:(x==2).mean()),p3=('pick',lambda x:(x==3).mean()),ng=('ngroups','mean'),s1=('skill1','median'),s2=('skill2','median'),s3=('skill3','median'),log13=('log13','mean'),sd=('log13','std')).round(3).to_string())
