"""samples up to 40 regions per country (80 for the US), keeps their daily weather, writes met.pkl and regions.csv"""
import glob,os,subprocess,numpy as np,pandas as pd,sys
D='/root/d/cy/'; rng=np.random.default_rng(2512); ME={}; RG=[]
for f in sorted(glob.glob(D+'meteo_maize_*.csv')):
    c=f[-6:-4]; a=[pd.read_csv(D+f'{t}_maize_{c}.csv').drop(columns='crop_name').drop_duplicates('adm_id').set_index('adm_id') for t in('soil','crop_calendar','location')]; R=a[0].join(a[1:],how='inner').dropna(subset=['awc','sos','latitude'])
    k=rng.choice(sorted(R.index.astype(str)),min(len(R),80 if c=='US' else 40),replace=False); open('/tmp/k.txt','w').write('\n'.join(f',{x},' for x in k))
    p=subprocess.Popen(['grep','-F','-f','/tmp/k.txt',f],stdout=subprocess.PIPE); h=open(f).readline().strip().split(','); M=pd.read_csv(p.stdout,names=h,dtype={'adm_id':str},usecols=['adm_id','date','tmin','tmax','prec','rad','vpd'])
    M['date']=pd.to_datetime(M.date.astype(str)); M=M[(M.date.dt.year>=2003)&(M.date.dt.year<=2023)&M.adm_id.isin(set(k))].dropna().drop_duplicates(['adm_id','date'])
    M['date']=M.date.dt.date; R.index=R.index.astype(str)
    for x,g in M.groupby('adm_id'): ME[x]=g.drop(columns='adm_id').sort_values('date').reset_index(drop=True); RG.append(dict(adm=x,c=c,awc=R.awc[x]/100,sos=R.sos[x],lat=R.latitude[x]))
    print(c,len(R),len(k),flush=True)
pd.to_pickle(ME,'/root/d/met.pkl'); pd.DataFrame(RG).to_csv('/root/d/regions.csv',index=False); print(pd.DataFrame(RG).describe())
