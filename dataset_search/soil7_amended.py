"""candidate 2, soil respiration (COSORE, github.com/bpbond/cosore, CC BY 4.0): daily table, split by place from non-outcome columns. usage: soil7.py DATASETS_DIR OUTDIR"""
import glob,os,re,sys,numpy as np,pandas as pd,pyreadr
from multiprocessing import Pool
V=['temp','moist','temp30','moist30','daylen','sitetemp']
def pickcol(d,pre):
    c=[(abs(float(x[len(pre):])-5),x) for x in d.columns if re.fullmatch(re.escape(pre)+r'[0-9.]+',x) and d[x].notna().mean()>=.5 and float(x[len(pre):])<=30]; return min(c)[1] if c else None
def f(p):
    k=os.path.basename(p)
    if k.startswith('TEST') or not os.path.exists(p+'/data/data.RDS'): return
    m=dict(re.findall(r'^(CSR_\w+):\s*(.*)$',open(p+'/DESCRIPTION.txt',encoding='utf8',errors='replace').read(),re.M)); d=list(pyreadr.read_r(p+'/data/data.RDS').values())[0]; T,S=pickcol(d,'CSR_T'),pickcol(d,'CSR_SM')
    if not T or not S or 'CSR_FLUX_CO2' not in d: return
    L=[l.split(',') for l in open(p+'/PORTS.txt',encoding='utf8',errors='replace') if l.strip() and l[0]!='#']; h=[x.strip() for x in L[0]]; ip,it=h.index('CSR_PORT'),h.index('CSR_TREATMENT'); ok={x[ip].strip() for x in L[1:] if len(x)>it and x[it].strip().strip('"').lower() in('none','control','')}
    if '0' not in ok and 'CSR_PORT' in d: d=d[pd.to_numeric(d.CSR_PORT,errors='coerce').map(lambda v:str(int(v)) if v==v else '').isin(ok)]
    d=d[d.CSR_FLUX_CO2.between(-1,50)]      # amendment 2a: impossible sensor values
    if not len(d): return
    d=d.assign(day=pd.to_datetime(d.CSR_TIMESTAMP_BEGIN).dt.tz_localize(None).dt.floor('D')); d.loc[~d[T].between(-40,60),T]=np.nan; d.loc[d[S]<0,S]=np.nan
    g=d.groupby('day').agg(temp=(T,'mean'),moist=(S,'mean'),flux=('CSR_FLUX_CO2','mean')); g=g.reindex(pd.date_range(g.index.min(),g.index.max())); lat=float(m['CSR_LATITUDE'])
    if not g.moist.quantile(.95)>0: return
    g['moist']/=g.moist.quantile(.95)            # sensors differ in unit and calibration
    g['temp30'],g['moist30']=g.temp.rolling(30,min_periods=15).mean(),g.moist.rolling(30,min_periods=15).mean(); dec=.409*np.sin(2*np.pi*g.index.dayofyear/365-1.39); g['daylen']=24/np.pi*np.arccos(np.clip(-np.tan(np.radians(lat))*np.tan(dec),-1,1)); g['sitetemp']=g.temp.mean()
    o=pd.DataFrame({f'{v}{t}':g[v].shift(7-t) for v in V for t in range(8)}); o['date']=g.index; o['flux']=g.flux; o=o.dropna(); o['site']=k; o['lat']=lat; o['lon']=float(m['CSR_LONGITUDE']); return o
if __name__=='__main__':
    with Pool(4) as p: R=[r for r in p.map(f,sorted(glob.glob(sys.argv[1]+'/*')),1) if r is not None and len(r)>=60]
    d=pd.concat(R,ignore_index=True); s=d.groupby('site').agg(lat=('lat','first'),lon=('lon','first'),n=('date','size')).reset_index(); r=np.pi/180; la,lo=s.lat.values*r,s.lon.values*r; km=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2)); p=np.arange(len(s))
    while True:
        q=np.array([p[km[i]<100].min() for i in range(len(s))])
        if (q==p).all(): break
        p=q
    s['place']=p; t=d.groupby('site').sitetemp0.first(); u=s.assign(t=s.site.map(t)).groupby('place').t.mean().sort_values().reset_index(); g=np.random.default_rng(20261231); u['role']=sum([list(g.permutation(['train','unseen'])) for _ in range((len(u)+1)//2)],[])[:len(u)]   # one of each pair of places with similar temperature
    s=s.merge(u[['place','role']],on='place'); s.to_csv(sys.argv[2]+'/soil_places.csv',index=False); d=d.merge(s[['site','place','role']],on='site'); C=['site','place','date']+[f'{v}{t}' for v in V for t in range(8)]
    a=d[d.role=='train'].copy(); a['y']=a.flux/a.groupby('site').flux.transform(lambda x:x.quantile(.95)); a[C+['y']].to_csv('soil_train.csv',index=False); d[d.role=='unseen'][C].to_csv('soil_unseen_no_outcome.csv',index=False)
    print(s.groupby('role').agg(places=('place','nunique'),sites=('site','size'),days=('n','sum'))); print(a.y.describe().round(3).to_dict())
