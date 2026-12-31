"""splits the leaf data by place from non-outcome columns only; writes the training rows, and the unseen rows WITHOUT the outcome. usage: split7.py wue.csv OUTDIR"""
import sys,numpy as np,pandas as pd
d=pd.read_csv(sys.argv[1],encoding='latin1',low_memory=False); d['row']=np.arange(len(d)); y=d.pop('Cond'); d=d.drop(columns='Trmmol')
V=['Photo','VPD','CO2S','PARin','Tleaf','Wregion2']; n0=len(d); d=d[(d[V]>-100).all(axis=1)&d[V].notna().all(axis=1)]; print('rows',n0,'->',len(d))
s=d.groupby('Location').agg(lat=('latitude','first'),lon=('longitude','first'),n=('row','size'),biome=('Tregion','first'),species=('Species','nunique')).reset_index()
R=np.pi/180; la,lo=s.lat.values*R,s.lon.values*R; km=6371*2*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
p=np.arange(len(s))
while True:
    q=np.array([p[km[i]<100].min() for i in range(len(s))])
    if (q==p).all(): break
    p=q
s['place']=p; n=s.groupby('place').n.sum(); s['use']=s.place.map(n)>=20
u=s[s.use].groupby('place').agg(n=('n','sum'),biome=('biome','first')).reset_index(); r=np.random.default_rng(20261231); u['rnd']=r.random(len(u)); u=u.sort_values(['biome','rnd']); u['role']=['train' if i%2==0 else 'unseen' for i in range(len(u))]
s=s.merge(u[['place','role']],on='place',how='left').fillna({'role':'left out (under 20 rows)'}); s.to_csv(sys.argv[2]+'/leaf_places.csv',index=False)
d=d.merge(s[['Location','place','role']],on='Location').rename(columns={'Species':'species'}); K=['row','place','Location','species']+V
t=d[d.role=='train'][K].copy(); t['y']=y.iloc[t.row.values].astype(float).values; t.to_csv('leaf_train.csv',index=False); d[d.role=='unseen'][K].to_csv('leaf_unseen_no_outcome.csv',index=False)
print(s.groupby('role').agg(places=('place','nunique'),sites=('Location','size'),rows=('n','sum'))); print('species shared',len(set(t.species)&set(d[d.role=='unseen'].species)),'of',d[d.role=='unseen'].species.nunique())
print(t.y.describe().to_string())
