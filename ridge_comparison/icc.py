import numpy as np,pandas as pd,loader,pick3 as P
for d in('sap','flux','fert','river'):
    D=P.load(d); s=[]
    for r in range(3):
        P.NTR=1600; I,_,_=P.repeat(D,d,r); g=D['group'][I]; X=D['X'][I]; f=lambda v:1-(v-pd.Series(v).groupby(g).transform('mean').values).var()/v.var(); s.append([f(X[:,-1,q]) for q in range(X.shape[2])]+[f(D['y'][I])])
    print(d,dict(zip(D['names']+['Y'],np.mean(s,0).round(2))),'mean inputs',np.mean(s,0)[:-1].mean().round(2))
