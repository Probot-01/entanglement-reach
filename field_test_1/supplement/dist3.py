"""Supplement B (SETTINGS_supplement.md): how far each unseen group's inputs lie from training. Inputs only until the last step."""
import os; os.environ['OPEN_UNSEEN']='yes'
import numpy as np,pandas as pd,pick3 as P,train3 as T,score3 as S
from scipy.stats import spearmanr
s=S.S('scores_final.csv.gz'); out=[]
def fit(name,cap):
    Z=P.load(name); X,y,g,_=S.unseen(name); r=np.random.default_rng(20261226); G={}
    A=Z['X'].reshape(len(Z['X']),-1); h=np.asarray(Z['hold']).astype(str); g=g.astype(str)
    tr=np.unique(h); w=np.array([1/(h==k).sum() for k in h]) if len(h)<1 else pd.Series(1/pd.Series(h).value_counts()).loc[h].values
    mu=np.average(A,axis=0,weights=w); sd=np.sqrt(np.average((A-mu)**2,axis=0,weights=w)); sd[sd==0]=1   # each training group counts equally
    f=lambda M:((M-mu)/sd).astype(np.float32)
    for lab,M,k in[('T',A,h),('U',X.reshape(len(X),-1),g)]:
        for u in np.unique(k): i=np.flatnonzero(k==u); G[lab,u]=f(M[r.permutation(i)[:cap]])
    keys=list(G); F=np.concatenate([G[k] for k in keys]); n=np.array([len(G[k]) for k in keys]); e=np.r_[0,n.cumsum()]; q=(F**2).sum(1); D=np.empty((len(keys),)*2)
    for a in range(len(keys)):
        d=np.sqrt(np.maximum(q[e[a]:e[a+1],None]+q[None]-2*F[e[a]:e[a+1]]@F.T,0)); t=np.add.reduceat(d.sum(0),e[:-1]); D[a]=t/(n[a]*n); D[a,a]=t[a]/(n[a]*max(n[a]-1,1))
    nt=len(tr)
    def en(a,p): p=np.array(p); W=D[np.ix_(p,p)]; return 2*D[a,p].mean()-D[a,a]-W.mean()
    base=np.array([en(a,[b for b in range(nt) if b!=a]) for a in range(nt)]); far=np.array([en(a,range(nt)) for a in range(nt,len(keys))])/np.median(base)
    return tr,base/np.median(base),pd.Series(far,[k[1] for k in keys[nt:]]),n
def rho(x,y):
    r=np.random.default_rng(0); b=[spearmanr(x[i],y[i])[0] for i in r.integers(0,len(x),(5000,len(x)))]; return '%.2f [%.2f, %.2f]'%(spearmanr(x,y)[0],*np.nanpercentile(b,[2.5,97.5]))
for name,cap in[('wheat',1000),('sap',300)]:
    tr,b,far,n=fit(name,cap); K=str(T.pickK(name)); print(f'\n{name}: {len(tr)} training groups (their own distance: {np.percentile(b,[0,25,75,100]).round(2)}), {len(far)} unseen; picked K={K}')
    d=s.d[(s.d.name==name)&(s.d.net=='tcn')&(s.d['where']=='unseen')&(s.d.kind==K)&s.d.n.isin([400,1600])]; sk=np.log(d.mse/d.const).groupby([d.group,d['sub']]).mean().groupby('group').mean()
    t=s.tab(name,'tcn',(400,1600)); t.index=t.index.astype(str); sk.index=sk.index.astype(str); q=pd.DataFrame({'distance':far,'error':np.exp(t[K]),'error_vs_constant':np.exp(sk),'ratio_K6':np.exp(t[K]-t['6'])}); assert len(q)==len(far) and q.notna().all().all(); q=q.sort_values('distance'); q.insert(0,'dataset',name); out.append(q)
    print('distance quartiles',far.quantile([0,.25,.5,.75,1]).round(2).tolist(),'| further than every training group:',(far>b.max()).sum()); print(q.round(3).to_string() if name=='wheat' else q.iloc[[0,1,2,-3,-2,-1]].round(3).to_string())
    v=lambda c:q[c].values; print('rank correlation of distance with: error',rho(v('distance'),v('error')),'| error/constant guess',rho(v('distance'),v('error_vs_constant')),'| ratio picked K / K=6',rho(v('distance'),v('ratio_K6')))
    h=q.distance>q.distance.median(); print('ratio, nearer half %.3f, further half %.3f'%tuple(np.exp(np.log(q.ratio_K6[m]).mean()) for m in(~h,h)))
pd.concat(out).to_csv('distance.csv',index_label='group')
