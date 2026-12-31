import sys; sys.path.insert(0,'/root/s')
import numpy as np,pandas as pd,reana as Q
d=pd.read_csv('/root/q12/q12.csv.gz',dtype=dict(group=str,sub=str,kind=str)); d['l']=np.log(d.mse); C={'flux':'2','sap':'1'}
print(d.groupby(['name','net','kind']).group.nunique().unstack()); T={}
for (n,net),g in d.groupby(['name','net']):
    m=g.groupby(['group','sub','rep','kind']).l.mean().groupby(['group','rep','kind']).mean().unstack('kind'); T[n,net]={k:m[k].unstack('rep').values for k in m}
    v=g.groupby(['kind','group'])[['mse','const']].mean().groupby('kind').mean(); print(n,net,'variance explained',(1-v.mse/v.const).round(3).to_dict())
for net in('tcn','linear'):
    for n in C:
        Q.show(f'{net} {n} chosen {C[n]}/12',[T[n,net][C[n]]-T[n,net]['12']]); Q.show(f'{net} {n} 1/12',[T[n,net]['1']-T[n,net]['12']])
    Q.show(f'{net} flux 2/1',[T['flux',net]['2']-T['flux',net]['1']]); Q.show(f'{net} both chosen/12',[T[n,net][C[n]]-T[n,net]['12'] for n in C]); Q.show(f'{net} both 1/12',[T[n,net]['1']-T[n,net]['12'] for n in C])
