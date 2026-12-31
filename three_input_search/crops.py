"""usage: crops.py barley|cropLE|cropGPP|wheat|cotton [logit|log]   Round 2 of PLAN.md; 99% intervals"""
import sys,itertools,pickle,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as H
from joblib import Parallel,delayed
which=sys.argv[1]; sc=sys.argv[2] if len(sys.argv)>2 else 'raw'; rng=np.random.default_rng(0); LEAF=40; C='/tmp/ds/crop/'
if which=='barley':
    import rdata
    d=rdata.read_rda(C+'hord.rda')['hordeum'].astype(float); d=d[np.isfinite(d.timeAf)]; d['y']=d.nCum/d.nViable; F=['temp','water','timeAf']; d['g']=d.temp.astype(str)+'_'+d.water.astype(str); LEAF=10
elif which.startswith('crop'):
    D=pickle.load(open('/tmp/flux.pkl','rb')); s=pd.read_csv('/tmp/ds/flux/info.csv'); c=sorted(set(s[s.igbp_land_use=='CRO'].sitename)&set(D.sitename.astype(str))); pick=set(rng.permutation(c)[:25]); L=[]; q='le' if which=='cropLE' else 'gpp'
    for n,f in zip(D.sitename.astype(str),D.forcing):
        if n in pick:
            f=f.apply(pd.to_numeric,errors='coerce').astype(float); f['rain30']=f.rain.rolling(30,min_periods=10).mean(); f=f[f[q+'_qc']>=.8].assign(g=n); L.append(f.sample(min(len(f),700),random_state=0))
    d=pd.concat(L); d['y']=d[q]; F=['ppfd','fapar','temp','vpd','vwind','rain30']; pd.Series(sorted(pick)).to_csv('opened_crop_towers.txt',index=False,header=False)
elif which=='wheat':
    d=pd.read_excel(C+'5120233/CaliforniaWheatTrials35years.xlsx'); F=['Total H2O (mm)','N Fertilizer (kg/ha)','Degree Days','Soil Temp (°C)']; d['y']=d['Yield (kg)']; d['g']=d.Location.astype(str)+d.Year.astype(str)
else:
    d=pd.read_csv(C+'4959654/Supplementary_data_CottonYield.txt',sep='\t',skiprows=1); d.columns=[str(x).strip() for x in d.columns]; k=list(d.columns[:4]); d=d.melt(k,var_name='g',value_name='y'); d['y']=pd.to_numeric(d.y,errors='coerce'); d=d.dropna(subset=['y']); d['y']-=d.groupby('g').y.transform('mean'); F=k[:3]
    for v in F[1:]: d[v]=pd.factorize(d[v].astype(str).str.strip())[0]
d[F+['y']]=d[F+['y']].apply(pd.to_numeric,errors='coerce'); d=d.dropna(subset=F+['y']); d=d[d.groupby('g').y.transform('size')>=(3 if which=='wheat' else 5)]; Y=d.y.values
if sc=='logit': Y=np.log((Y+.025)/(1.025-Y))
if sc=='log': Y=np.log(np.clip(Y,np.quantile(Y[Y>0],.02),None))
G=np.array(sorted(d.g.unique())); k=min(10,len(G)); fo=d.g.map(dict(zip(rng.permutation(G),np.arange(len(G))%k))).values; w=1/d.groupby('g').y.transform('size').values; K=[1,2,3]+([len(F)] if len(F)>3 else [])
def run(j,f): a=fo!=f; return j,f,H(max_iter=300,learning_rate=.05,min_samples_leaf=LEAF,early_stopping=False,random_state=0,interaction_cst=[set(c) for c in itertools.combinations(range(len(F)),j)]).fit(d[F].values[a],Y[a],w[a]/w[a].mean()).predict(d[F].values[~a])
P={j:np.zeros(len(d)) for j in K}
for j,f,p in Parallel(2)(delayed(run)(j,f) for j in K for f in range(k)): P[j][fo==f]=p
mu=np.average(Y,weights=w); V=np.average((Y-mu)**2,weights=w); E=pd.DataFrame({j:(Y-P[j])**2 for j in K}).groupby(d.g.values).mean()/V; B=rng.integers(0,len(E),(4000,len(E)))
print(which,sc,'groups',len(G),'rows',len(d),'R2',(1-E.mean()).round(3).to_dict())
for a,b in zip(K,K[1:]): v=(E[a]-E[b]).values; q=np.percentile(v[B].mean(1),[.5,99.5]); print(f"   {b} minus {a}: {v.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]")
