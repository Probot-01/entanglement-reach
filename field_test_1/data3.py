"""Experiment 3: builds the four datasets. Unseen groups are refused unless OPEN_UNSEEN=yes, set only after the decision to run.
usage: data3.py check | wheat | sap        check = rebuild two opened maize countries and compare with Part 1's rows"""
import sys,os,re,io,struct,zlib,pickle,time,urllib.request,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
H='../'; sys.path.insert(0,H+'cybench'); OPEN=os.environ.get('OPEN_UNSEEN')=='yes'
WTRAIN='US AR IN DE FR IT HU'.split(); D='/root/d/wh/'; P=8
# ---------- CY-Bench ----------
def fetch(crop,countries):
    assert OPEN or crop=='maize' and set(countries)<={'HU','FR'} or set(countries)<=set(WTRAIN),'unseen country'
    import rc; r=rc.R(rc.U,rc.n); C=8_000_000; W=('yield','crop_calendar','ndvi','fpar','meteo','soil_moisture'); J=[i for i in pickle.load(open('/root/d/cy/idx.pkl','rb')) if os.path.basename(i[0]) in {f'{k}_{crop}_{c}.csv' for k in W for c in countries}]
    assert len(J)==len(W)*len(countries),len(J)
    with ThreadPoolExecutor(8) as ex:
        for n,o,c,u in sorted(J,key=lambda i:i[2]):
            p=D+os.path.basename(n)
            if os.path.exists(p): continue
            h=r.get(o,o+30); nl,el=struct.unpack('<HH',h[26:30]); m=struct.unpack('<H',h[8:10])[0]; a=o+30+nl+el; z=zlib.decompressobj(-15); w=0
            with open(p+'.part','wb') as f:
                for s in range(a,a+c,8*C):
                    for b in ex.map(lambda k:r.get(k,min(a+c,k+C)),range(s,min(a+c,s+8*C),C)): q=z.decompress(b) if m else b; f.write(q); w+=len(q)
            assert w==u,(n,w,u); os.rename(p+'.part',p)
def past(m): return m.T.shift(1).rolling(5,min_periods=4).mean().T
def one(a):     # Part 1's build (part1/final/build_final.py) with rain and radiation added
    crop,c=a; R=lambda k,**z:pd.read_csv(f"{D}{k}_{crop}_{c}.csv",**z)
    y=R('yield'); y=y[y['yield']>0].drop_duplicates(['adm_id','harvest_year']); Y=y.pivot(index='adm_id',columns='harvest_year',values='yield').reindex(columns=range(1995,2024))
    k=R('crop_calendar').groupby('adm_id')[['sos','eos']].first(); ids=sorted(set(Y.index)&set(k.index))
    if c in('US','BR'): ids=sorted(np.random.default_rng(0).choice(ids,min(400,len(ids)),replace=False))
    if crop=='wheat' and c in('IN','AR','AU'):   # season labels that differ from the calendar year of harvest. India: year 1990 means 1990-91, so wheat is cut in spring of the next year (ICRISAT documentation). Argentina: 1969/70 is stored as 1970, but most regions harvest by December 1969 (dates in the yield file). Australia: ABARES years are financial years ending in June, so 2021 is the crop cut around December 2020
        Y=Y.rename_axis(None,axis=1); late=k.eos.reindex(Y.index)>=244; Y=pd.concat([Y.T.shift(1).T]) if c=='IN' else pd.concat([Y[late].T.shift(-1).T,Y[~late]]).sort_index(); Y.columns.name='harvest_year'
    k=k.loc[ids]; L=((k.eos-k.sos)%365).clip(lower=60); lab=(Y/past(Y)).stack(); lab=lab[lab.index.get_level_values(0).isin(ids)]; out={}
    for name,cols in (('ndvi',{'ndvi':'ndvi'}),('fpar',{'fpar':'fpar'}),('meteo',{'temp':'tavg','rain':'prec','rad':'rad'}),('soil_moisture',{'water':'rsm'})):
        g=[]
        for q in R(name,usecols=['adm_id','date',*cols.values()],chunksize=2_000_000):
            q=q[q.adm_id.isin(ids)]; t=pd.to_datetime(q.date.astype(str)); s=q.adm_id.map(k.sos); e=q.adm_id.map(k.eos); doy=t.dt.dayofyear; p=((doy-s)%365/q.adm_id.map(L)*P); u=p<P
            z=pd.DataFrame(dict(a=q.adm_id,y=t.dt.year+((e<s)&(doy>=s)),p=p,**{v:q[x] for v,x in cols.items()}))[u].astype({'p':int}).groupby(['a','y','p']); g.append(z.agg(['sum','count']))
        g=pd.concat(g).groupby(level=[0,1,2]).sum()
        for v in cols:
            h=(g[v]['sum']/g[v]['count'].where(g[v]['count']>0)).unstack('p')
            for p in range(P): m=h[p].unstack('y').reindex(columns=range(2001,2024)); out[f'{v}{p}']=(m-past(m)).stack()
    x=pd.DataFrame(out).dropna(); x.index.names=lab.index.names=['adm_id','year']; x['r']=lab; x=x.dropna().reset_index(); x['y']=(x.r<.85).astype(int); x['cc']=c; return x
# ---------- SAPFLUXNET ----------
def daylen(lat,doy): d=.409*np.sin(2*np.pi*doy/365-1.39); return 24/np.pi*np.arccos(np.clip(-np.tan(np.radians(lat))*np.tan(d),-1,1))
def sapsite(a):
    site,f,lat,I,U=a
    def get(n):
        o,c,t=I[n]
        for k in range(5):
            try: b=urllib.request.urlopen(urllib.request.Request(U,headers={'Range':f'bytes={o}-{o+c+400}'}),timeout=100).read(); break
            except Exception as x: err=x; time.sleep(3*k+2)
        else: raise err
        a,x=struct.unpack('<HH',b[26:30]); b=b[30+a+x:30+a+x+c]; return pd.read_csv(io.BytesIO(zlib.decompress(b,-15) if t==8 else b),low_memory=False)
    e,s=get(f'0.1.5/csv/plant/{f}_env_data.csv'),get(f'0.1.5/csv/plant/{f}_sapf_data.csv')
    def num(d):   # daily means; a day needs 3 of 4 of the readings that column has on a full day (its 90th percentile), because many files put slow sensors on a fast time grid
        day=pd.to_datetime(d.TIMESTAMP.astype(str).str[:10]); d=d.drop(columns=[c for c in d if 'TIMESTAMP' in c]).apply(pd.to_numeric,errors='coerce'); g=d.groupby(day); k=g.count(); n=k.where(k>0).quantile(.9); m=g.mean().where((k>0)&(k>=.75*n)); return m.asfreq('D')
    E,S=num(e),num(s); S=S/S.quantile(.95).where(lambda q:q>0); y=S.mean(axis=1); C=lambda c:E[c] if c in E else pd.Series(np.nan,E.index)
    ta=C('ta'); es=.6108*np.exp(17.27*ta/(ta+237.3)); vpd=C('vpd').fillna(es*(1-C('rh')/100)); light=C('sw_in').fillna(C('ppfd_in')/2.1)
    X=pd.DataFrame(dict(ta=ta,vpd=vpd,light=light,wind=C('ws'),rain30=C('precip').rolling(30,min_periods=10).mean())); X['daylen']=daylen(lat,X.index.dayofyear.values)
    Z=pd.concat({f'{c}{7-l}':X[c].shift(l) for c in X for l in range(8)},axis=1); Z['y']=y.reindex(Z.index); Z['site']=site; return Z.dropna().rename_axis('day').reset_index()
def sap(which):
    M=pd.read_csv(H+'field_test_1/sapfluxnet_sites.csv'); m=M[M.role.str.startswith('training') if which=='train' else M.role=='TEST']; assert which=='train' or OPEN,'unseen sites'
    import zipfile,rc; U="https://zenodo.org/api/records/3971689/files/0.1.5.zip/content"; n=int(urllib.request.urlopen(urllib.request.Request(U,headers={"Range":"bytes=0-0"})).headers["Content-Range"].split("/")[1])
    I={i.filename:(i.header_offset,i.compress_size,i.compress_type) for i in zipfile.ZipFile(io.BufferedReader(rc.R(U,n),1<<20)).infolist()}; J=[(s,f,l,{k:v for k,v in I.items() if f'/{f}_' in k},U) for s,f,l in zip(m.site,m.file,m.lat)]
    with Pool(4) as p: L=p.map(sapsite,J,1)
    for s,l in zip(m.site,L):
        if len(l)<60: print('left out, under 60 usable days:',s,len(l))
    d=pd.concat([l for l in L if len(l)>=60]); d=d.merge(M[['site','cluster']],on='site').rename(columns={'cluster':'place'}); d.to_csv(f'/root/d/sap3_{which}.csv',index=False); print(d.groupby('site').agg(n=('y','size'),mean=('y','mean'),sd=('y','std'),place=('place','first')).round(2).to_string())
if __name__=='__main__':
    if sys.argv[1]=='check':
        fetch('maize',['HU','FR']); o=pd.read_csv(H+'part1/final/rows_pilot_countries.csv')
        for c in('HU','FR'):
            n=one(('maize',c)); a=o[o.cc==c].set_index(['adm_id','year']); b=n.set_index(['adm_id','year']); i=a.index.intersection(b.index); F=[f'{v}{p}' for v in('ndvi','fpar','temp','water') for p in range(8)]+['r','y']; print(c,'rows old/new/shared',len(a),len(b),len(i),'largest difference',np.abs(a.loc[i,F].values-b.loc[i,F].values).max())
    if sys.argv[1]=='wheat':
        fetch('wheat',WTRAIN)
        with Pool(3) as p: d=pd.concat(p.map(one,[('wheat',c) for c in WTRAIN],1))
        d['region']=np.where(d.cc.isin(['US','AR','IN']),d.adm_id.str[:5],d.adm_id.str[:3]); d.to_csv('/root/d/wheat3_train.csv',index=False); print(d.groupby('cc').agg(n=('y','size'),stressed=('y','mean'),first=('year','min'),last=('year','max'),units=('adm_id','nunique'),regions=('region','nunique')).round(3).to_string())
    if sys.argv[1]=='sap': sap('train')
    if sys.argv[1]=='wheat_test':
        assert OPEN; C='BR ES AU EL RO LT PT CZ FI BE DK EE NL CN PL LV'.split(); fetch('wheat',C)
        with Pool(3) as p: d=pd.concat(p.map(one,[('wheat',c) for c in C],1))
        n=d.groupby('cc').size(); print('left out, under 30 rows:',n[n<30].to_dict()); d=d[d.cc.map(n)>=30]; d.to_csv('/root/d/wheat3_test.csv',index=False); print(d.groupby('cc').agg(n=('y','size'),stressed=('y','mean'),first=('year','min'),last=('year','max'),units=('adm_id','nunique')).round(3).to_string())
    if sys.argv[1]=='sap_test': assert OPEN; sap('test')
