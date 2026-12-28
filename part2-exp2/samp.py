import pandas as pd,numpy as np,datetime as dt
R=pd.read_csv('/root/d/regions.csv'); ME=pd.read_pickle('/root/d/met.pkl'); c=[]
for r in R.itertuples():
    M=ME[r.adm]; j=np.array([d.toordinal() for d in M.date]); g=[]
    for y in range(2003,2023):
        a=dt.date(y,1,1).toordinal()+int(r.sos)-1; q=M[(j>=a)&(j<a+120)]
        if len(q)==120: g.append((q.prec.sum(),(q.tmin.mean()+q.tmax.mean())/2))
    c.append((np.mean([x[0] for x in g]) if g else np.nan,np.mean([x[1] for x in g]) if g else np.nan,len(g)))
R[['crain','ctemp','ny']]=c; R=R[R.ny>=18]
for a,b in (('crain','gr'),('ctemp','gt'),('awc','gs')): R[b]=pd.qcut(R[a].rank(method='first'),3,labels=False)
R['group']=R['gr']*9+R['gt']*3+R['gs']; R.to_csv('/root/d/regions2.csv',index=False); print(len(R)); print(R.groupby('group').agg(n=('adm','size'),nc=('c','nunique'),rain=('crain','mean'),temp=('ctemp','mean'),awc=('awc','mean')).round(2).to_string())
g=np.random.default_rng(20261225); S=R.loc[R.index.repeat(8),['adm','c','awc','sos','lat','group']].reset_index(drop=True); S.insert(0,'id',range(len(S))); S['year']=g.integers(2003,2023,len(S)); S['nit']=g.uniform(20,220,len(S)); S['sow']=g.integers(-20,21,len(S)); S.to_csv('/root/d/samples.csv',index=False)
S.sample(600,random_state=0).to_csv('/root/d/samples_w.csv',index=False)
