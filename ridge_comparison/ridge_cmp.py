import sys; sys.path.insert(0,'/root/s')
import numpy as np,pandas as pd,reana as Q
K=Q.K
for net in('tcn','linear'):
    V=[]
    for ds in('sap','flux','fert','barley'):
        d=pd.read_csv(f'ridge_{ds}.csv.gz',dtype=dict(group=str,sub=str)); d['l']=np.log(d.mse); d['group']=d.name if ds=='barley' else d.group
        if ds=='barley': d['sub']=d.name
        T=Q.T[ds,net]; 
        A=Q.A[(Q.A.ds==ds)&(Q.A.net==net)]; A=A.assign(group=A.name) if ds=='barley' else A
        if ds=='barley': A=A.assign(sub=A.name)
        pv=lambda x,k:x[x.kind==k].groupby(['group','sub','rep']).l.mean().groupby(['group','rep']).mean().unstack('rep')
        for r in('ridge'+K[ds],):
            a,b=pv(A,K[ds]).align(pv(d,r),join='inner'); assert len(a)==len(pv(A,K[ds])),(len(a),len(pv(d,r))); v=(a-b).values; c,_=Q.ci([v]); print(net,ds,'circuit K',K[ds],'/ ridge of same order',c)
        if ds!='barley': V.append(v)
        c=pv(A,'6'); a,b=c.align(pv(d,'ridge'+K[ds]),join='inner'); print('     K=6 / ridge',Q.ci([(a-b).values])[0])
        g=d[d.kind=='ridge'+K[ds]].groupby('group')[['mse','const']].mean().mean(); print('     ridge variance explained',round(1-g.mse/g.const,3))
    print(net,'sap+flux+fert',Q.ci(V)[0])
