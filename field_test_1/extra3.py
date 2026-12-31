"""Simple variations of the main result, from the scored errors. No new test."""
import numpy as np,pandas as pd
d=pd.read_csv('fm/scores_final.csv.gz',dtype={'kind':str,'group':str}); d=d[(d['where']=='unseen')&(d.net=='tcn')&d.n.isin([400,1600])]
for q,k in(('wheat','2'),('sap','1')):
    z=d[(d.name==q)&d.kind.isin([k,'6'])]; w=np.log(z.pivot_table(index=['n','rep','group','sub'],columns='kind',values='mse')); v=w[k]-w['6']; g=v.groupby(['n','rep','group']).mean().groupby('group').mean(); a=z.groupby(['kind','group']).mse.mean().groupby('kind').mean()
    print(q,'mean %.3f median %.3f'%tuple(np.exp([g.mean(),g.median()])),'| without 5 largest gains %.3f'%np.exp(g.sort_values().iloc[5:].mean()),'| ordinary averages of squared error %.3f'%(a[k]/a['6']),'| repeats lower:',int((v.groupby('rep').mean()<0).sum()),'of 20'); print(np.exp(g).round(3).sort_values().to_dict())
for q in('wheat','sap'):
    z=pd.read_csv('fm/scores_final.csv.gz',dtype={'kind':str,'group':str}); z=z[(z.name==q)&z.net.isin(['tcn'])&z.n.isin([400,1600])]; g=z.groupby(['where','kind','group'])[['mse','const']].mean(); print(q,'error as share of a constant guess'); print((g.mse/g.const).groupby(['where','kind']).mean().unstack().round(3).to_string()); l=np.log(z.pivot_table(index=['where','group'],columns='kind',values='mse',aggfunc=lambda x:np.exp(np.log(x).mean()))); print('log-average error against K=6'); print(np.exp(l.sub(l['6'],axis=0)).groupby('where').mean().round(3).to_string())
