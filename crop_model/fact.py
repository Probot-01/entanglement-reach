"""Sobol shares by number of inputs combined, one region-year per group. Ranges as in step2/wofost.py."""
import sys,itertools,datetime as dt,numpy as np,pandas as pd,sim
def place(r):
    q=(np.arange(3)+.5)/3; lv=[.4+1.2*q,-3+6*q,.8+.4*q,.08+.14*q,20+200*q,np.round(-20+40*q).astype(int)]; M=sim.MET[r['adm']]; b=dt.date(r['year'],1,1)+dt.timedelta(int(r['sos'])-1); M=M[(M.date>=b-dt.timedelta(40))&(M.date<=b+dt.timedelta(270))]; R=[]
    for (a,rf),(t,dT),(c,sf) in itertools.product(*map(enumerate,lv[:3])):
        m=M.copy(); m['vpd']=np.maximum(0,sim.es(m.tmax+dT)-(sim.es(m.tmax)-m.vpd)); m['tmin']+=dT; m['tmax']+=dT; m['prec']*=rf; m['rad']*=sf; w=sim.W(m,r['lat'],2.)   # vapour pressure kept as observed
        for f,ds in enumerate(lv[5]):
            s=b+dt.timedelta(int(ds)); pp=sim.run(sim.PP,w,.15,200.,s)
            for (d,awc),(e,n) in itertools.product(enumerate(lv[3]),enumerate(lv[4])): R.append((a,t,c,d,e,f,sim.run(sim.NW,w,awc,n,s),pp))
    return r['group'],r['adm'],r['year'],pd.DataFrame(R,columns="rain temp rad awc nit sow y pp".split())
if __name__=="__main__":
    import multiprocessing as mp; G=pd.read_csv('/root/d/regions2.csv'); g=np.random.default_rng(5); S=pd.concat(x.sample(1,random_state=int(g.integers(1e9))) for _,x in G.groupby('group')); S['year']=g.integers(2003,2023,len(S))
    with mp.Pool(4,sim.init) as p:
        for o in p.imap_unordered(place,S.to_dict('records')): pd.to_pickle(o,f'/root/d/fact_{o[0]}.pkl'); print(o[:3],len(o[3]),flush=True)
