"""field data: open chains (c) and second design (z) against the ring"""
import sys; sys.path.insert(0,'/root/s'); import os
import numpy as np,pandas as pd,reana as Q
L=[pd.read_csv(f,dtype=dict(group=str,sub=str,kind=str)) for f in('/root/r1/jf_a.csv.gz','/root/r1/jf_b.csv.gz') if os.path.exists(f)]
E=pd.concat(L); E['ds']=E.name.str.split(':').str[0]; E['l']=np.log(E.mse); print(E.groupby(['ds','net','kind','n']).size().unstack())
def piv(g): return g.groupby(['group','sub','rep','kind']).l.mean().groupby(['group','rep','kind']).mean().unstack('kind')
R={}
for net in('tcn','linear'):
    for ds in[d for d in('sap','flux','fert','barley') if d in set(E.ds)]:
        ns=[1600] if ds=='barley' else [400,1600]
        A=Q.A[(Q.A.ds==ds)&(Q.A.net==net)&Q.A.n.isin(ns)&(Q.A['where']=='unseen')] if 'where' in Q.A else Q.A[(Q.A.ds==ds)&(Q.A.net==net)&Q.A.n.isin(ns)]
        B=E[(E.ds==ds)&(E.net==net)]
        if ds=='barley': A=A.assign(group=A.name,sub=A.name); B=B.assign(group=B.name,sub=B.name)
        a,b=piv(A),piv(B); assert a.index.equals(b.index),(len(a),len(b)); m=a.join(b); M={k:m[k].unstack('rep').values for k in m}; R[ds,net]=M; k=Q.K[ds]
        kc,kz=k if k in'12' else k+'c',('1' if k=='1' else k+'z')
        for n,x,y in(('ring chosen/full',k,'6'),('chain chosen/full',kc,'6c'),('second design chosen/full',kz,'6z'),('full chain/ring','6c','6'),('full second/ring','6z','6'))+((('chosen chain/ring',kc,k),) if k=='3' else ())+((('chosen second/ring',kz,k),('second design chosen/K=1',kz,'1')) if k!='1' else ()):
            Q.show(f'{net} {ds} {n}',[M[x]-M[y]])
    if ('fert',net) in R:
        P=dict(ring=lambda k:(k,'6'),chain=lambda k:(k,'6c'),second=lambda k:('1' if k=='1' else k+'z','6z'))
        for q,f in P.items(): Q.show(f'{net} sap+flux+fert {q} chosen/full',[R[d,net][f(Q.K[d])[0]]-R[d,net][f(Q.K[d])[1]] for d in('sap','flux','fert')])
        Q.show(f'{net} sap+flux+fert full chain/ring',[R[d,net]['6c']-R[d,net]['6'] for d in('sap','flux','fert')])
