import numpy as np,pandas as pd,score6 as S
d=pd.read_csv('scores_river.csv.gz',dtype=dict(kind=str,group=str,sub=str)); r=pd.read_csv('ridge_river.csv.gz',dtype=dict(group=str,sub=str)); print(r.head(3)); print({c:r[c].unique()[:5] for c in('n','kind') if c in r})
r['l']=np.log(r.mse); 
for net in('tcn','linear'):
    X=S.tab(d,net)
    for o in(1,2,3):
        q=r[(r.kind==f'ridge{o}')]; q=q.groupby(['group','sub','rep']).l.mean().groupby(['group','rep']).mean().unstack('rep')
        for k in(['2','6','1b'] if o==2 else ['1b'] if o==1 else []):
            a,b=X[k].align(q,join='inner'); assert a.shape==X[k].shape==q.shape,(a.shape,q.shape); S.show(f'{net} gate {k} / ridge{o}',a-b)
g=r.groupby(['kind','group'])[['mse','const']].mean().groupby('kind').mean(); print(1-g.mse/g.const)
