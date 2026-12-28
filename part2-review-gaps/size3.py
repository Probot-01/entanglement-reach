import glob,numpy as np,pandas as pd,torch,train3 as T,score3 as S
from multiprocessing import Pool
if __name__=='__main__':
    for t in(0,1): a,b=(torch.load(f'{p}/sap_400_linear_1_{t}.pt',weights_only=False)['val'] for p in('rc','/root/w3/runs')); print('old K=1 trained again, largest difference in validation error %.1e'%abs(a-b).max())
    with Pool(4) as p: d=pd.concat(p.map(S.one,[(f,True) for f in sorted(glob.glob('r3/*.pt'))],1))
    d=d[d['where']=='unseen']; k=['name','n','net','kind','rep']; t=d.drop_duplicates(k+['trial']); assert (t.groupby(k).trial.nunique()==3).all(); d=d.merge(t.loc[t.groupby(k).val.idxmin(),k+['trial']],on=k+['trial']); d.to_csv('scores_1b.csv.gz',index=False)
    o=pd.read_csv('scores_final.csv.gz',dtype={'kind':str,'group':str,'sub':str}); o=o[(o['where']=='unseen')&o.name.isin(['wheat','sap'])]; pd.concat([o,d.astype({'group':str,'sub':str})]).to_csv('scores_with_1b.csv.gz',index=False)
    s=S.S('scores_with_1b.csv.gz'); Z=(400,1600); G=lambda q,a,b,net,ns:(lambda t:(t[a]-t[b]).dropna().values)(s.tab(q,net,ns))
    for net in('tcn','linear'):
        print(f'\n===== {net}, 400 and 1,600 rows')
        for q in('sap','wheat'):
            for a in('1b','1'): print(q,f'{a} / other:',{b:S.sh(S.boot([G(q,a,b,net,Z)])) for b in('6','1','2','3','mix','prod','tanh','none') if a!=b}); v=G(q,a,'6',net,Z); print('     lower than K=6 in',(v<0).sum(),'of',len(v),'| by size',{n:S.sh(S.boot([G(q,a,'6',net,(n,))])) for n in Z})
        print('both datasets, main comparison with 1b in the K=1 role (sap 1b, wheat K=2) / K=6:',S.sh(S.boot([G('sap','1b','6',net,Z),G('wheat','2','6',net,Z)])),'| always 1b / K=6:',S.sh(S.boot([G(q,'1b','6',net,Z) for q in('sap','wheat')])))
