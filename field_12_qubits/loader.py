"""one loader for all opened datasets, training side; unseen side for scoring"""
import numpy as np,pandas as pd,pick3 as P
_p3=P.load
import pick5                       # replaces P.load by its own
FV=['rain','rain30','rain365','pet','temp','soil']
def load(name):
    if name=='river':
        d=pd.read_csv('/root/w/river_train.csv'); g=d.place.astype(str).values; return dict(X=np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in FV],-1),y=d.y.values.astype(float),group=g,hold=g,names=FV)
    if name in('flux','fert'): return pick5.load(name)
    return _p3(name)
P.load=load
def unseen(name):
    if name=='river': d=pd.read_csv('/root/w/river_test.csv'); return np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in FV],-1),d.y.values.astype(float),d.place.astype(str).values,d.site.astype(str).values
    if name in('flux','fert'): d=pd.read_csv(f'/root/w/{name}_test.csv'); X,_=pick5.frame(d,name); return X,d.y.values.astype(float),d.place.astype(str).values,(d.site if name=='flux' else d.place).astype(str).values
    if name=='sap':
        d=pd.read_csv('/root/d/sap3_test.csv'); d=pd.concat([g.sample(min(len(g),300),random_state=0) for _,g in d.groupby('site')]); V=['ta','vpd','light','wind','rain30','daylen']; return np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in V],-1),d.y.values,d.place.astype(str).values,d.site.values
    import pyreadr; d=list(pyreadr.read_r(P.H+'three_input_search/barley_hordeum.rda').values())[0]; d=d[np.isfinite(d.timeAf.astype(float))]; w,v=name[7:].split('='); d=d[d[w]==float(v)]; g=np.array([name[7:]]*len(d)); return d[['temp','water','timeAf']].values.astype(float)[:,None],d.nCum.astype(float).values/d.nViable.astype(float).values,g,g

_l,_u=load,unseen
def two(X): return np.concatenate([X[:,-1],X[:,:-1].mean(1)],1)[:,None]      # value on the day, mean of the seven days before
def load(name):
    D=_l(name); return dict(D,X=two(D['X']),names=[v+a for a in('','_w') for v in D['names']])
def unseen(name): X,y,g,s=_u(name); return two(X),y,g,s
P.load=load
