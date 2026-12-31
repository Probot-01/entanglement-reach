"""Planned side results that score5.py could not print (missing SAPFLUXNET coordinates made every distance empty), plus robustness checks added AFTER the result was seen. Main numbers are not touched. usage: side5.py scores_final.csv.gz"""
import sys,json,numpy as np,pandas as pd
from score5 import boot,sh
from data5 import km
d=pd.read_csv(sys.argv[1],dtype={'kind':str,'group':str,'sub':str}); d=d[d['where']=='unseen']; d['l']=np.log(d.mse); K={'fert':'1b','flux':'2'}
def tab(q,keep=None,net='tcn',reps=None,col='l'):
    e=d[(d['name']==q)&d.net.isin([net,'plain'])]; e=e if keep is None else e[e['sub'].isin(keep)]; e=e if reps is None else e[e.rep.isin(reps)]; return e.pivot_table(index=['group','sub'],columns='kind',values=col).groupby('group').mean()
r=lambda t,a,b:sh(boot([(t[a]-t[b]).values]))
I=pd.read_csv('flux_sites.csv').set_index('sitename'); q=pd.read_csv('../field_test_1/sapfluxnet_sites.csv').dropna(subset=['lat','lon']); near=pd.Series([km(a,b,q.lat.values,q.lon.values).min() for a,b in zip(I.lat,I.lon)],I.index); used=set(d[d['name']=='flux']['sub']); print('SAPFLUXNET sites with coordinates',len(q))
for n,s in(('over 50 km from every SAPFLUXNET site',set(near.index[near>50])),('within 50 km',set(near.index[near<=50])),('crop towers',set(I.index[I.igbp_land_use=='CRO'])),*(('type '+c,set(I.index[I.igbp_land_use==c])) for c in('ENF','GRA','WET','DBF','EBF','OSH'))):
    s=s&used; t=tab('flux',s) if s else []; print('flux',n,'| sites',len(s),'places',len(t),{o:r(t,'2',o) for o in('6','1b')} if len(t)>2 else '')
t=tab('fert'); g=pd.read_csv('fert_places.csv').set_index('place').region; print('fertiliser by region, 1b / K=6',{x:r(t[t.index.map(g)==x],'1b','6') for x in('ESA','WA')}); print('both, whatever the entry check',sh(boot([(tab(x)[K[x]]-tab(x)['6']).values for x in K])))
print('\nfertiliser, each unseen place, error relative to K=6'); print(np.exp(t[['1b','1','2','3','none','plain']].sub(t['6'],axis=0)).round(3).to_string())
print('\nROBUSTNESS, added after the result'); t=tab('flux'); v=t['2']-t['6']; w=t['2']-t['1b']; x=t['2']-t['1']
print('flux without the 10 places that favour K=2 most: /K6',sh(boot([np.sort(v)[10:]])),'/1b',sh(boot([np.sort(w)[10:]]))); print('median ratio /K6 %.3f /1b %.3f /old K1 %.3f'%tuple(np.exp([v.median(),w.median(),x.median()])),'| lower than 1b in',(w<0).sum(),'and than old K=1 in',(x<0).sum(),'of',len(v))
m=tab('flux',col='mse'); print('ratio of plain average squared errors: 2/6 %.3f, 2/1b %.3f, 2/old 1 %.3f'%tuple((m['2'].mean()/m[o].mean()) for o in('6','1b','1')))
R=[tab('flux',reps=[i]) for i in range(20)]; print('repeats (of 20) in which K=2 is lower on average: than 6:',sum((a['2']-a['6']).mean()<0 for a in R),'1b:',sum((a['2']-a['1b']).mean()<0 for a in R),'old 1:',sum((a['2']-a['1']).mean()<0 for a in R)); s=np.array([(a['2']-a['1']).mean() for a in R]); 
rng=np.random.default_rng(1)
for q,a,b in(('flux','2','6'),('flux','2','1b'),('flux','2','1'),('fert','1b','6')):     # places AND repeats resampled: training luck counted too
    Q=np.stack([(tab(q,reps=[i])[a]-tab(q,reps=[i])[b]).values for i in range(20)]); s=[Q[rng.integers(0,20,20)][:,rng.integers(0,Q.shape[1],Q.shape[1])].mean() for _ in range(4000)]; print(q,a,'/',b,'%.3f [%.3f, %.3f] resampling repeats too'%(np.exp(Q.mean()),*np.exp(np.percentile(s,[2.5,97.5])))); 
    if (q,b)!=('flux','1b') and (q,b)!=('flux','1'): globals()['S_'+q]=np.array(s)
print('main test, resampling repeats too: %.3f [%.3f, %.3f]'%(np.exp((S_flux.mean()+S_fert.mean())/2),*np.exp(np.percentile((S_flux+S_fert)/2,[2.5,97.5]))))
