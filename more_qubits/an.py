"""usage: an.py DIR N   matched range against full range, 8 and 12 qubits (PLAN_A parts 2 and 3); and ridge votes"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,glob,numpy as np,pandas as pd
d=pd.concat(pd.read_csv(f,dtype={'kind':str}) for f in glob.glob(sys.argv[1]+'/*.csv')); N=sys.argv[2]; key=['fam','k','n','kind','rep']
t=d.groupby(key+['trial']).val.first().reset_index(); assert (t.groupby(key).trial.nunique()==3).all(); d=d.merge(t.loc[t.groupby(key).val.idxmin(),key+['trial']],on=key+['trial']); d['s']=d['shift']+' '+d.level.astype(str); d['le']=np.log(d.err)
MAIN=['none 0.0','mean 0.5','mean 1.0','mean 1.5','spread 0.5','spread 1.5','spread 2.0','corr 0.3','corr 0.6']; d=d[d.s.isin(MAIN)]
W=d.pivot_table(index=['fam','k','n','s','rep'],columns='kind',values='le'); R=W.index.get_level_values('rep').nunique(); B=np.random.default_rng(0).integers(0,R,(10000,R)); r=[]
for (f,k,n,s),g in W.groupby(['fam','k','n','s']):
    ks=sorted([c for c in g if g[c].notna().all()],key=int); v=(g[str(k)]-g[N]).values; b=v[B].mean(1); o=dict(f=f,k=k,n=n,s=s,r=np.exp(v.mean()),hi=np.exp(np.percentile(b,97.5)),lo=np.exp(np.percentile(b,2.5)),best=min(ks,key=lambda z:g[z].mean()))
    if k>1: v=(g[str(k)]-g['1']).values; o.update(r1=np.exp(v.mean()),hi1=np.exp(np.percentile(v[B].mean(1),97.5)))
    r.append(o)
r=pd.DataFrame(r); print('qubits',N,'repeats',R,'conditions',len(r),'interval below 1:',(r.hi<1).sum(),'mean below 1:',(r.r<1).sum(),'clearly above 1:',(r.lo>1).sum(),'median ratio %.3f'%r.r.median(),'range %.2f-%.2f'%(r.r.min(),r.r.max()))
print('against K=1:',(r[r.k>1].hi1<1).sum(),'of',(r.k>1).sum()); print('best range = order in',(r.best==r.k.astype(str)).sum(),'of',len(r)); print(r.groupby(['k','n']).r.median().unstack().round(3)); print(r[r.hi>=1].round(3).to_string())
print(np.exp(W.groupby('k').mean()).round(3).to_string())
print(r.groupby(['k','best']).size().unstack(fill_value=0)); z=d.drop_duplicates(key); print('best checkpoint step' if 'step' in z else z.columns.tolist())
