"""Fresh test, daily streamflow of Brazilian rivers (CAMELS-BR 1.2, Zenodo 15025488, CC BY 4.0). usage: data6.py split | train | test
split reads places and sizes only. test is refused unless OPEN_UNSEEN=yes and LOCK_B_weights.txt exists."""
import sys,os,io,zipfile,numpy as np,pandas as pd
from multiprocessing import Pool
Z='/root/f/br/'; HERE=os.path.dirname(os.path.abspath(__file__))+'/'; OUT='/root/w/'
FV=['rain','rain30','rain365','pet','temp','soil']
def split():
    a=pd.read_csv(Z+'a/camels_br_location.txt',sep=r'\s+',engine='python',on_bad_lines='skip',usecols=['gauge_id','gauge_lat','gauge_lon']); t=pd.read_csv(Z+'a/camels_br_topography.txt',sep=r'\s+'); h=pd.read_csv(Z+'a/camels_br_human_intervention.txt',sep=r'\s+'); d=t[['gauge_id','area']].merge(h[['gauge_id','regulation_degree']]).merge(a,how='left')
    d=d[(d.area<=20000)&(d.regulation_degree<=10)].copy(); d['basin']=d.gauge_id//10000000; d['place']=d.gauge_id//1000000      # first two digits of the gauge number = sub-basin of the national water agency
    r=np.random.default_rng(20261230); S=set()
    for b,g in d.groupby('basin'): p=r.permutation(sorted(g.place.unique())); k=len(p)//2+(int(r.integers(2)) if len(p)%2 else 0); S|=set(p[:k])
    d['role']=np.where(d.place.isin(S),'train','TEST'); d.to_csv(HERE+'br_sites.csv',index=False); print(d.groupby('role').agg(rivers=('gauge_id','size'),places=('place','nunique'))); print(d.groupby(['basin','role']).place.nunique().unstack())
def get(z,i): 
    n=[q for q in z.namelist() if f'/{i}_' in q][0]; f=pd.read_csv(io.BytesIO(z.read(n)),sep=r'\s+'); f.index=pd.to_datetime(f[['year','month','day']]); return f[~f.index.duplicated()].asfreq('D')
def one(a):
    i,which=a; q,p,e,t,s=(get(zipfile.ZipFile(Z+f'{k}.zip'),i) for k in('03','05','07','09','10')); x=pd.DataFrame(dict(rain=p.p_mswep,pet=e.pet_gleam,temp=t.tmean_era5land,soil=s.sm_rootzone_gleam)); x['rain30']=x.rain.rolling(30,min_periods=25).mean(); x['rain365']=x.rain.rolling(365,min_periods=330).mean()
    X=pd.concat({f'{c}{7-l}':x[c].shift(l) for c in FV for l in range(8)},axis=1); y=q.streamflow_mm.where((q.qual_control_by_ana==1)&(q.streamflow_mm>=0)); X['y']=np.log(y.reindex(X.index)+.1); X=X['1990':'2020'].dropna()
    if len(X)<365: return None
    X['site']=i; X['place']=i//1000000; return X.sample(min(len(X),300 if which=='train' else 200),random_state=0)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='split': split(); sys.exit()
    if m=='test': assert os.environ.get('OPEN_UNSEEN')=='yes' and os.path.exists(HERE+'LOCK_B_weights.txt'),'unseen places are closed'
    d=pd.read_csv(HERE+'br_sites.csv'); g=d[d.role==dict(train='train',test='TEST')[m]].gauge_id
    with Pool(4) as p: L=[x for x in p.map(one,[(i,m) for i in g],2) if x is not None]
    f=pd.concat(L,ignore_index=True); f.to_csv(OUT+f'river_{m}.csv',index=False); print(m,'rows',len(f),'rivers',f.site.nunique(),'places',f.place.nunique())
