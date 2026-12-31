"""Location-safe split of SAPFLUXNET. Sites within 50 km form one cluster, and a cluster is never on both sides. Uses coordinates and variable lists only, no sap flow.
Rule: a cluster with an opened pilot site goes to training; any other cluster holding a site first drawn for testing goes to testing whole; the rest is training."""
import pandas as pd,numpy as np
from scipy.sparse.csgraph import connected_components as cc
M=pd.read_csv('/root/d/sap_xy.csv'); M=M[M.role!='reserved, lacks an input'].reset_index(drop=True)
la,lo=np.radians(M.lat.values),np.radians(M.lon.values); D=2*6371*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
M['cluster']=cc(D<50)[1]; P=set(M[M.role.str.startswith('opened')].cluster); T=set(M[M.role=='reserved, TEST'].cluster)-P
M['new']=np.where(M.role.str.startswith('opened'),'training (opened pilot)',np.where(M.cluster.isin(T),'TEST','training (reserved)'))
print(pd.crosstab(M.role,M.new)); print('clusters',M.groupby('new').cluster.nunique().to_dict()); a,b=(M.new=='TEST').values,(M.new!='TEST').values
print('nearest training-test distance km',D[np.ix_(a,b)].min().round(1)); print('changed',M[(M.role=='reserved, TEST')&b].site.tolist(),M[(M.role=='reserved, training')&a].site.tolist()); M.to_csv('/root/d/sap_new.csv',index=False)
