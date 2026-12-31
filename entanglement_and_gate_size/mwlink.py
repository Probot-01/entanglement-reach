"""Exploratory: inside K=6, does a repeat with more trained entanglement have a higher error?"""
import numpy as np,pandas as pd,glob; from scipy.stats import spearmanr; M=pd.read_csv('mw_exp12.csv',dtype={'K':str}); r=np.random.default_rng(0)
def pick(d,key): t=d.groupby(key+['trial']).val.first().reset_index(); return d.merge(t.loc[t.groupby(key).val.idxmin(),key+['trial']],on=key+['trial'])
rd=lambda p:pd.concat(pd.read_csv(f,dtype={'kind':str}) for f in glob.glob(p+'/*.csv')); a=pick(rd('e1'),['fam','k','n','kind','rep']); a=a[a['shift']=='none'].assign(data=lambda x:'sim_'+x.fam+'_'+x.k.astype(str),l=lambda x:np.log(x.err))
b=pick(rd('e2'),['n','kind','f','s']); b=b.assign(rep=b.f*10+b.s,l=np.log(b.mse)).groupby(['n','kind','rep','f']).l.mean().reset_index(); b['l']-=b.groupby(['n','kind','f']).l.transform('mean'); b['data']='crop'
for nm,d in(('simulation, no shift (12 settings)',a),('crop model (2 sizes, centred inside each climate)',b)):
    for K in'236':
        z=M[M.K==K].merge(d[d.kind==K],on=['data','n','rep']); c=[spearmanr(g.Q1,g.l)[0] for _,g in z.groupby(['data','n'])]; print(nm,'K',K,'mean rank correlation of Q1 with log error %.2f'%np.mean(c),'range %.2f to %.2f'%(min(c),max(c)))
e=pd.read_csv('mw_exp3.csv',dtype={'K':str}); s=pd.read_csv('scores_with_1b.csv.gz',dtype={'kind':str}); s=s.assign(l=np.log(s.mse)).groupby(['name','n','net','kind','rep']).l.mean().reset_index()
for q in('sap','wheat'):
    for K in'236': z=e[(e.data==q)&(e.K==K)].merge(s.rename(columns={'name':'data','kind':'K'}),on=['data','n','net','K','rep']); c=[spearmanr(g.Q1,g.l)[0] for _,g in z.groupby(['n','net'])]; print(q,'K',K,np.round(c,2),'(20 repeats each)')
