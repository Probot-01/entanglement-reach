"""usage: order.py flux|aci|marri|air raw|log [min rows per leaf]   Trees whose branches may use 1, 2, 3 or all inputs; whole groups left out. See PLAN.md"""
import sys,itertools,pickle,numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as H
from joblib import Parallel,delayed
which,sc=sys.argv[1:3]; LEAF=int(sys.argv[3]) if len(sys.argv)>3 else 40; MIN=5 if which=='air' else 20; rng=np.random.default_rng(0)
if which=='flux':
    D=pickle.load(open('/tmp/flux.pkl','rb')); pick=rng.permutation(sorted(D.sitename.astype(str)))[:60]; L=[]
    for s,f in zip(D.sitename.astype(str),D.forcing):
        if s in pick:
            f=f.apply(pd.to_numeric,errors='coerce').astype(float); f['rain30']=f.rain.rolling(30,min_periods=10).mean(); f=f[f.gpp_qc>=.8].assign(g=s); f=f.sample(min(len(f),500),random_state=0); L.append(f)
    d=pd.concat(L); F=['ppfd','fapar','temp','vpd','co2','rain30']; y='gpp'; pd.Series(sorted(pick)).to_csv('../three_input_search/opened_flux_sites.txt',index=False,header=False)
elif which=='aci': d=pd.read_csv('/tmp/ds/flux/aci.csv',encoding='utf-8-sig'); F=['Pci','Tleaf','Qin']; y='A'; d['g']=d.Species
elif which=='air': d=pd.read_csv('/tmp/ds/air/a.dat',sep=r'\s+',header=None,names=['freq','angle','chord','speed','thick','dB']); F=['freq','angle','chord','speed','thick']; y='dB'; d['g']=d.angle.astype(str)+'_'+d.chord.astype(str)+'_'+d.speed.astype(str)
else: d=pd.read_csv('/tmp/ds/flux/marri.csv',low_memory=False); d['Growth']=pd.to_numeric(d['Room#'],errors='coerce'); F=['Ci','Tleaf','PARi','VpdL']; y='Photo'; d['g']=d.PotID.astype(str)
d[F+[y]]=d[F+[y]].apply(pd.to_numeric,errors='coerce'); d=d.dropna(subset=F+[y]); n=d.groupby('g')[y].transform('size'); d=d[n>=MIN]; Y=d[y].values if sc=='raw' else np.log(d[y].clip(lower=np.quantile(d[y][d[y]>0],.02)).values)
G=np.array(sorted(d.g.unique())); fold=dict(zip(rng.permutation(G),np.arange(len(G))%10)); fo=d.g.map(fold).values; w=1/d.groupby('g')[y].transform('size').values; K=[1,2,3,len(F)] if len(F)>3 else [1,2,3]
def run(k,f,s):
    a=fo!=f; m=H(max_iter=300,learning_rate=.05,min_samples_leaf=LEAF,early_stopping=False,random_state=s,interaction_cst=[set(c) for c in itertools.combinations(range(len(F)),k)]); return k,f,m.fit(d[F].values[a],Y[a],w[a]/w[a].mean()).predict(d[F].values[~a])
P={k:np.zeros(len(d)) for k in K}
for k,f,p in Parallel(4)(delayed(run)(k,f,0) for k in K for f in range(10)): P[k][fo==f]=p
mu=np.average(Y,weights=w); V=np.average((Y-mu)**2,weights=w); E=pd.DataFrame({k:(Y-P[k])**2 for k in K}).groupby(d.g.values).mean()/V
print(which,sc,'groups',len(G),'rows',len(d),'R2',(1-E.mean()).round(3).to_dict())
B=rng.integers(0,len(E),(4000,len(E)))
for a,b in zip(K,K[1:]):
    v=(E[a]-E[b]).values; q=np.percentile(v[B].mean(1),[2.5,97.5]); print(f"   {b} minus {a}: {v.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]")
