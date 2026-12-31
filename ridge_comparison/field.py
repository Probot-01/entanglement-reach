"""train and score extra ranges on opened field data. usage: field.py JOBS.json OUT.csv.gz   job = [dataset,n,net,kind,trial,steps,batch]"""
import os,sys,json; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd,torch,loader,pick3 as P,train3 as T,multiprocessing as mp
def one(j):
    f='runs/'+T.fname(j)
    if os.path.exists(f+'.pkl'): return pd.read_pickle(f+'.pkl')
    torch.set_num_threads(1); D,sec=T.job(*j); name,n,net,kind,trial,_,_=j; Z=P.load(name); o=T.order(name,Z['names']); m=T.Net(net,kind,trial,Z['X'].shape[1],T.pickK(name)); m.load_state_dict(D['state']); m.eval(); X,y,g,sub=loader.unseen(name)
    x=torch.tensor(np.stack([np.clip((X[:,:,o]-D['mu'][r])/D['sd'][r],-8,8) for r in range(T.R)]),dtype=torch.float32)
    with torch.no_grad(): p=torch.cat([m(c) for c in x.split(500,1)],1).numpy()*np.array(D['b'])[:,None]+np.array(D['a'])[:,None]
    e=(p-y)**2; q=(np.array(D['a'])[:,None]-y)**2; code,u=pd.factorize(sub); w=np.bincount(code); first=[g[np.argmax(code==c)] for c in range(len(u))]; L=[]
    for r in range(T.R): a,b=np.bincount(code,e[r])/w,np.bincount(code,q[r])/w; L+=[(name,n,net,kind,trial,r,'unseen',first[c],u[c],w[c],a[c],b[c],D['val'][r]) for c in range(len(u))]
    d=pd.DataFrame(L,columns='name n net kind trial rep where group sub m mse const val'.split()); torch.save(D,f); d.to_pickle(f+'.pkl'); print(*j,f'{sec:.0f}s',flush=True); return d
if __name__=='__main__':
    os.makedirs('runs',exist_ok=True); J=json.load(open(sys.argv[1]))
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as p: d=pd.concat(list(p.imap_unordered(one,J)))
    k=['name','n','net','kind','rep']; t=d.drop_duplicates(k+['trial']); assert (t.groupby(k).trial.nunique()==3).all(); d=d.merge(t.loc[t.groupby(k).val.idxmin(),k+['trial']],on=k+['trial']); d.to_csv(sys.argv[2],index=False); print('DONE',len(d))
