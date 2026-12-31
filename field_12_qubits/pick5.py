"""Picks K and runs the entry check on training places only, with experiment 3's code (pick3.py); only the data loader is new. Run: pick5.py"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,itertools,datetime,numpy as np,pandas as pd,pick3 as P
from multiprocessing import Pool
FV=['light','fapar','temp','vpd','co2','rain30']; FN=['N','P','K','Y0']
def frame(d,name): return (np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in FV],-1),FV) if name=='flux' else (d[FN].values.astype(float)[:,None],FN)
def load(name):
    d=pd.read_csv(f'/root/w/{name}_train.csv'); X,V=frame(d,name); g=d.place.astype(str).values; return dict(X=X,y=d.y.values.astype(float),group=g,hold=g,names=V)
P.load=load
def score(o,W): return sum(W[o[a],o[b]] for a,b in ((0,1),(2,3),(4,5)))+sum(W[o[a],o[b]] for a,b in ((0,1),(0,2),(1,2),(3,4),(3,5),(4,5)))
if __name__=='__main__':
    with Pool(4) as p: R=p.map(P.run,[(n,s) for s in range(20) for n in('flux','fert')],1)
    json.dump(R,open('pick_raw.json','w')); O=dict(saved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='minutes'))
    for n in('flux','fert'):
        r=[x for x in R if x['name']==n]; v=[sum(x['pick']==k for x in r) for k in(1,2,3)]; W=np.mean([x['P'] for x in r],0); s=float(np.mean([x['signal'] for x in r]))
        O[n]=dict(K=int(np.argmax(v))+1,votes_K1_K2_K3=v,signal=s,passes=s>=.05,qubit_order=[FV[i] for i in max(itertools.permutations(range(6)),key=lambda o:score(o,W))] if n=='flux' else ['N','P','Y0','N','P','K'])
        print(n,O[n],'rows',r[0]['n'],'CV error/variance',np.round(np.mean([x['cv'] for x in r],0),3),'signal range',round(min(x['signal'] for x in r),3),round(max(x['signal'] for x in r),3))
    json.dump(O,open('PICKS.json','w'),indent=1)
