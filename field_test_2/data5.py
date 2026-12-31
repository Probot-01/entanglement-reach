"""Fresh test: builds both datasets. usage: data5.py split | train | test     test is refused unless OPEN_UNSEEN=yes and LOCK_weights.txt exists."""
import sys,os,re,pickle,numpy as np,pandas as pd
Z='/root/x/za/'; H='../'; HERE=H+'field_test_2/'; OUT='/root/w/'
def km(a,b,c,d): a,b,c,d=map(np.radians,(a,b,c,d)); return 12742*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
# ---------- fertiliser trials ----------
PLACE={'eldoret':'Eldoret','embu':'Embu','kandara':'Kandara','kisii':'Kisii','kitale':'Kitale','machakos':'Machakos','njoro':'Njoro','bdf':'MW-BDF','sls':'MW-SLS','ngoma':'Ngoma','nyagatare':'Nyagatare','musanze':'Musanze-Burera','burera':'Musanze-Burera','bugesera':'Bugesera','huye':'Huye',
 'ilonga':'Ilonga','mav':'Mav','mlingano':'Mlingano-Muheza','muheza':'Mlingano-Muheza','selian':'Selian','dared':'Dareda','kwedizinga':'Kwedizinga','uyole':'Uyole','mt. mak':'Mt Makulu','mtmuk':'Mt Makulu','masek':'Msekera','cho':'Choma','kasama':'Kasama','chit':'Chitapa',
 'bengou':'Bengou','konni':'Konni','maradi':'Maradi','magaria':'Magaria','kagara':'Kagara','mir':'Mir','sark':'Sark','kol':'ML-Kol','bema':'ML-Bema','kou':'ML-Kou','cam':'ML-Cam','kebila':'ML-Kebila','oxic':'ML-millet','acqui':'ML-millet','aquic':'ML-millet','dori':'Dori','boni':'Boni-Hounde','hounde':'Boni-Hounde'}
def place(s):
    s=str(s).strip().lower(); k=[p for p in PLACE if s.startswith(p)]; assert k,s; return PLACE[max(k,key=len)]
def fert():
    """one row per plot: N, P, K rates, unfertilised yield of the same field, gain in yield over it"""
    L=[]; A=pd.read_excel(Z+'4958653/a.xlsx',sheet_name=None); S=pd.read_excel(Z+'4950653/a.xlsx',sheet_name=None); M=pd.read_excel(Z+'4970193/a.xlsx',sheet_name=None)
    def add(d,site,field,N,P,K,y,crop,reg,ok): L.append(pd.DataFrame(dict(place=[place(s) for s in site],field=crop+'|'+reg+'|'+field.astype(str),N=pd.to_numeric(N,errors='coerce'),P=pd.to_numeric(P,errors='coerce'),K=pd.to_numeric(K,errors='coerce'),yld=pd.to_numeric(y,errors='coerce'),crop=crop,region=reg))[np.asarray(ok)])
    j=lambda *c:c[0].astype(str).str.strip().str.cat([x.astype(str).str.strip().str.lower() for x in c[1:]],sep='/')
    d=A['Kenya']; t=d.Trt.astype(str).str.lower(); m=d.Manure; bad=t.str.contains('diag|int|man|s2.5')|~(m.isna()|(m.astype(str)=='0')); add(d,d.SY1,j(d.SY,d.SY1,d.V),d.N,d.P,d.K,d.GrainYld,'maize','ESA',~bad)
    d=A['Malawi']; add(d,d.L,j(d.SY,d.L),d.N,d.P,d.K,d.GrainYld,'maize','ESA',d.t<=15)
    d=A['Rwanda']; add(d,d.District,j(d.Sy,d['Farmer name'],d.V),d.N,d.P,d.K,d.GrainYld,'maize','ESA',~d.Treatment.astype(str).str.lower().str.contains('diag|zn|mg'))
    d=A['Tanzania']; add(d,d.S,j(d.SY,d.S,d.V),d.N,d.P,d.K,d.GrainYld,'maize','ESA',d['T']<=15)
    d=A['Zambia'].rename(columns=lambda c:c.strip()); add(d,d.S,j(d.SY,d.S,d.Variety),d.N,d.P,d.K,d.GrainYld,'maize','ESA',~(d.D.fillna(0)>0)&(d['T']<=15))
    for B,crop,y in((S,'sorghum','SorGrYd'),(M,'millet','PMGrYd')):     # treatments 1-15 share one manure and intercropping regime within each country
        for k in('NigerOST','NigerOFT','Mali'):
            d=B[k]; s=d.Soil if 'Soil' in d else d.Site; add(d,s,j(pd.Series(k,d.index),d.SY,s),d.Nrate,d.Prate,d.Krate,d[y],crop,'WA',d.Trt<=(16 if k=='Mali' else 15))
        d=B['BurkinaFasoDori']; s=d.Site if 'Site' in d else pd.Series('Dori',d.index); add(d,s,j(pd.Series('BF',d.index),s,d.Year),d.Nrate,d.Prate,d.Krate,d[y+'' if y in d else y[:-1]+'ld'],crop,'WA',(d[[c for c in d if 'Manure' in str(c)][0]]==0)&(d.Trt<=16))
    d=pd.concat(L,ignore_index=True).dropna(subset=['N','P','K','yld']); z=(d.N==0)&(d.P==0)&(d.K==0); g=d[z].groupby('field').yld.agg(['mean','size']); g=g[g['size']>=2]['mean']
    d=d[~z&d.field.isin(g.index)].copy(); d['Y0']=d.field.map(g); d['y']=d.yld-d.Y0; return d.drop(columns='yld')
def split_fert(d):     # half of the places of each region, drawn at random; a place is never on both sides
    r=np.random.default_rng(20261228); T=[]
    for reg in('ESA','WA'): p=np.array(sorted(d[d.region==reg].place.unique())); T+=list(r.permutation(p)[:len(p)//2])
    return set(T)
# ---------- flux towers ----------
def flux_roles():
    i=pd.read_csv(Z+'14808331/info.csv'); o=set((open(H+'three_input_search/opened_flux_sites.txt').read()+open(H+'three_input_search/opened_crop_towers.txt').read()).split()); i['opened']=i.sitename.isin(o); i=i[~i.igbp_land_use.isin(['WAT','SNO'])].reset_index(drop=True); a=i[i.opened]
    i['near_train_km']=[km(x,y,a.lat.values,a.lon.values).min() for x,y in zip(i.lat,i.lon)]; q=pd.read_csv(H+'field_test_1/sapfluxnet_sites.csv'); i['near_sapfluxnet_km']=[km(x,y,q.lat.values,q.lon.values).min() for x,y in zip(i.lat,i.lon)]
    i['role']=np.where(i.opened,'train',np.where(i.near_train_km>50,'TEST','left out, near training')); L=np.full(len(i),-1); c=0
    for s in range(len(i)):      # sites within 50 km of each other form one place
        if L[s]>=0: continue
        st=[s]; L[s]=c
        while st:
            k=st.pop(); n=np.where((km(i.lat[k],i.lon[k],i.lat.values,i.lon.values)<=50)&(L<0))[0]; L[n]=c; st+=list(n)
        c+=1
    i['place']=L; bad=set(i[i.role=='train'].place); i.loc[(i.role=='TEST')&i.place.isin(bad),'role']='left out, near training'; return i
FV=['light','fapar','temp','vpd','co2','rain30']
def flux(which):
    D=pickle.load(open('/root/x/flux.pkl','rb')); D.columns=[str(c) for c in D.columns]; I=pd.read_csv(HERE+'flux_sites.csv').set_index('sitename'); O=[]
    for s,f in zip(D.sitename.astype(str),D.forcing):
        if s not in I.index or I.role[s]!=which: continue
        f=f.copy(); f.columns=[str(c) for c in f.columns]; day=pd.to_datetime(f.date.astype(str),errors='coerce') if f.date.dtype==object else pd.to_datetime(f.date.astype(float),unit='D'); f=f.drop(columns='date').apply(pd.to_numeric,errors='coerce').astype(float); f.index=day; f=f[~f.index.duplicated()].asfreq('D')
        X=pd.DataFrame(dict(light=f.ppfd,fapar=f.fapar,temp=f.temp,vpd=f.vpd,co2=f.co2,rain30=f.rain.rolling(30,min_periods=10).mean())); Q=pd.concat({f'{c}{7-l}':X[c].shift(l) for c in X for l in range(8)},axis=1); Q['y']=f.gpp.where(f.gpp_qc>=.8); Q=Q.dropna()
        if len(Q)<100: continue
        Q['site']=s; Q['place']=I.place[s]; Q['igbp']=I.igbp_land_use[s]; O.append(Q.sample(min(len(Q),700 if which=='train' else 300),random_state=0))
    return pd.concat(O,ignore_index=True)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='split':
        i=flux_roles(); i[['sitename','lat','lon','igbp_land_use','place','role','near_train_km','near_sapfluxnet_km']].to_csv(HERE+'flux_sites.csv',index=False); print(i.groupby('role').agg(sites=('sitename','size'),places=('place','nunique')))
        d=fert(); T=split_fert(d); q=d.groupby(['region','place']).agg(plots=('N','size'),fields=('field','nunique'),crops=('crop',lambda x:'+'.join(sorted(set(x))))).reset_index(); q['role']=np.where(q.place.isin(T),'TEST','train'); q.to_csv(HERE+'fert_places.csv',index=False); print(q.to_string()); print(q.groupby('role').agg(places=('place','size'),plots=('plots','sum'),fields=('fields','sum')))
    else:
        if m=='test': assert os.environ.get('OPEN_UNSEEN')=='yes' and os.path.exists(HERE+'LOCK_weights.txt'),'unseen places are closed'
        role={'train':'train','test':'TEST'}[m]; d=fert(); q=pd.read_csv(HERE+'fert_places.csv').set_index('place').role; d=d[d.place.map(q)==role]; d.to_csv(OUT+f'fert_{m}.csv',index=False); f=flux(role); f.to_csv(OUT+f'flux_{m}.csv',index=False); print(m,'fertiliser: plots',len(d),'places',d.place.nunique(),'fields',d.field.nunique(),'| flux: rows',len(f),'sites',f.site.nunique(),'places',f.place.nunique())
