"""error of the ridge model that picks the range, on unseen groups: same rows as the circuits, order = range used in the paper (and 1), penalty from grouped folds. usage: ridge_unseen.py DATASET"""
import os,sys; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd,loader,pick3 as P,json
from multiprocessing import Pool
K=dict(flux=2,sap=1,fert=1,barley=3,river=2)
def one(a):
    name,n,s=a; D=P.load(name); P.NTR=n; I,_,_=P.repeat(D,name,s); X=D['X'][I]; mu,sd=X.mean((0,1)),X.std((0,1))+1e-9; y=D['y'][I]; g=D['group'][I]; F,S,_=P.feats(np.clip((X-mu)/sd,-8,8)); U,yu,gu,su=loader.unseen(name); G,_,_=P.feats(np.clip((U-mu)/sd,-8,8)); o=[]
    for k in(1,2,3):
        q=S[k-1]; i=int(P.cv(F[:,:q],y,g,5,np.random.default_rng([s,9])).mean(0).argmin()); e=(P.path(F[:,:q],y,G[:,:q])[i]-yu)**2; t=pd.DataFrame(dict(group=gu,sub=su,mse=e,const=(y.mean()-yu)**2)).groupby(['group','sub']).mean().reset_index(); o.append(t.assign(name=name,n=n,rep=s,kind=f'ridge{k}'))
    return pd.concat(o)
if __name__=='__main__':
    z=sys.argv[1]; J=[f'barley:temp={v}' for v in(8,12,16,20,24,28)]+[f'barley:water={v}' for v in(-1.5,-1.2,-.9,-.6,-.3,0.)] if z=='barley' else [z]
    with Pool(2) as p: d=pd.concat(p.map(one,[(j,n,s) for j in J for n in(400,1600) for s in range(20)],1))
    d.to_csv(f'ridge_{z}.csv.gz',index=False); print(z,'DONE')
