"""candidate 3, stem mass (BAAD): split by place from non-outcome columns. usage: tree7.py baad_data.csv OUTDIR"""
import sys,numpy as np,pandas as pd
d=pd.read_csv(sys.argv[1],encoding='latin1',low_memory=False); d['row']=np.arange(len(d)); d=d[d.growingCondition.isin(['FW','FE','PM','PU'])&d['d.bh'].between(.02,.3)&d[['h.t','latitude','longitude','m.st']].notna().all(axis=1)]; y=d['m.st'].astype(float); d=d[['row','studyName','species','latitude','longitude','d.bh','h.t']].rename(columns={'d.bh':'diam','h.t':'height'}); d['abslat']=d.latitude.abs()
s=d.groupby(['latitude','longitude']).size().rename('n').reset_index(); r=np.pi/180; la,lo=s.latitude.values*r,s.longitude.values*r; km=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2)); p=np.arange(len(s))
while True:
    q=np.array([p[km[i]<100].min() for i in range(len(s))])
    if (q==p).all(): break
    p=q
s['place']=p; u=s.groupby('place').agg(n=('n','sum'),lat=('latitude',lambda x:x.abs().mean())).reset_index(); u=u[u.n>=5].sort_values(['lat','place']); g=np.random.default_rng(20261231); u['role']=sum([list(g.permutation(['train','unseen'])) for _ in range((len(u)+1)//2)],[])[:len(u)]
s=s.merge(u[['place','role']],on='place',how='left').fillna({'role':'left out (under 5 trees)'}); s.to_csv(sys.argv[2]+'/tree_places.csv',index=False); d=d.merge(s[['latitude','longitude','place','role']],on=['latitude','longitude'])
a=d[d.role=='train'].copy(); a['y']=y.reindex(y.index).to_numpy()[pd.Index(pd.read_csv(sys.argv[1],usecols=['studyName'],encoding='latin1').index[y.index]).get_indexer(a.row)]; a.to_csv('tree_train.csv',index=False); d[d.role=='unseen'].to_csv('tree_unseen_no_outcome.csv',index=False)
print(s.groupby('role').agg(places=('place','nunique'),trees=('n','sum'))); b=d[d.role=='unseen']; print('studies on both sides',len(set(a.studyName)&set(b.studyName)),'of',b.studyName.nunique(),'| species shared',len(set(a.species)&set(b.species)),'of',b.species.nunique()); print(a.y.describe().round(3).to_dict())
