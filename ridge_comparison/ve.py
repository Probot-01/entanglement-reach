import sys; sys.path.insert(0,'/root/s')
import numpy as np,pandas as pd,reana as Q
for ds in('sap','flux','fert','barley'):
    d=pd.read_csv(f'ridge_{ds}.csv.gz',dtype=dict(group=str,sub=str)); 
    if ds=='barley': d['group']=d.name; d['sub']=d.name
    A=Q.A[(Q.A.ds==ds)]; A=A.assign(group=A.name,sub=A.name) if ds=='barley' else A
    f=lambda x,m:(lambda g:round(1-g[m].mean()/g.const.mean(),3))(x.groupby(['group','sub'])[[m,'const']].mean().groupby('group').mean())
    h=lambda x:round(1-np.exp(np.log(x.mse/x.const).groupby([x.group,x['sub'],x.rep]).mean().groupby(['group','rep']).mean().groupby('group').mean().mean()),3)
    k=Q.K[ds]; r=d[d.kind=='ridge'+k]; print(ds,'ridge',f(r,'mse'),h(r),*[(n,f(A[(A.net==n)&(A.kind==k)],'mse'),h(A[(A.net==n)&(A.kind==k)])) for n in('tcn','linear')] if 'const' in A else A.columns.tolist())
