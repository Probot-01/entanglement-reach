"""Scoring of the river test (PLAN_B.md). usage: score6.py predict | test"""
import sys,os,glob,json,numpy as np,pandas as pd,torch,loader,pick3 as P,train3 as T
from multiprocessing import Pool
HERE=os.path.dirname(os.path.abspath(__file__))+'/'
def one(a):
    f,where=a; torch.set_num_threads(1); D=torch.load(f,weights_only=False); name,n,net,kind,trial,_,_=D['job']; Z=P.load(name); o=T.order(name,Z['names']); m=T.Net(net,kind,trial,Z['X'].shape[1],T.pickK(name)); m.load_state_dict(D['state']); m.eval()
    if where=='unseen': assert os.environ.get('OPEN_UNSEEN')=='yes'; X,y,g,sub=loader.unseen(name)
    else: X,y=Z['X'],Z['y']; g=sub=Z['hold']; k=np.random.default_rng(777).random(len(y))<.2; X,y,g,sub=X[k],y[k],g[k],sub[k]; k=P.even(np.random.default_rng(778),np.arange(len(y)),g,3000); X,y,g,sub=X[k],y[k],g[k],sub[k]
    x=torch.tensor(np.stack([np.clip((X[:,:,o]-D['mu'][r])/D['sd'][r],-8,8) for r in range(T.R)]),dtype=torch.float32)
    with torch.no_grad(): p=torch.cat([m(c) for c in x.split(500,1)],1).numpy()*np.array(D['b'])[:,None]+np.array(D['a'])[:,None]
    e=(p-y)**2; q=(np.array(D['a'])[:,None]-y)**2; code,u=pd.factorize(sub); w=np.bincount(code); first=[g[np.argmax(code==c)] for c in range(len(u))]
    return pd.DataFrame([(name,n,net,kind,trial,r,where,first[c],u[c],w[c],a_,b_,D['val'][r]) for r in range(T.R) for a,b in [(np.bincount(code,e[r])/w,np.bincount(code,q[r])/w)] for c,(a_,b_) in enumerate(zip(a,b))],columns='name n net kind trial rep where group sub m mse const val'.split())
def predict():
    F=sorted(glob.glob(HERE+'river_runs/*.pt')); assert len(F)==138,len(F)
    with Pool(4) as p: d=pd.concat(p.imap_unordered(one,[(f,w) for w in('familiar','unseen') for f in F],4))
    P.NTR=400; D=P.load('river'); H=pd.concat([pd.DataFrame(dict(rep=r,group=sorted(set(D['hold'][P.repeat(D,'river',r)[1]])),held=1)) for r in range(T.R)]); d=d.merge(H,on=['rep','group'],how='left'); d=d[~((d['where']=='familiar')&(d.held==1))].drop(columns='held')
    k=['n','net','kind','rep']; t=d.drop_duplicates(k+['trial']); assert (t.groupby(k).trial.nunique()==3).all(); d=d.merge(t.loc[t.groupby(k).val.idxmin(),k+['trial']],on=k+['trial']); d.to_csv(HERE+'scores_river.csv.gz',index=False); print(d.groupby('where').group.nunique())
B=10000
def tab(d,net,ns=(400,1600),where='unseen'):   # place x repeat, per gate
    q=d[d.net.isin([net,'plain'])&d.n.isin(ns)&(d['where']==where)]; q=q.assign(l=np.log(q.mse)).groupby(['group','sub','rep','kind']).l.mean().groupby(['group','rep','kind']).mean().unstack('kind'); return {k:q[k].unstack('rep') for k in q}
def ci(v):
    v=np.asarray(v); r=np.random.default_rng(0); G,R=v.shape; W=r.multinomial(G,np.ones(G)/G,B)/G; a=W@v.mean(1); W=r.multinomial(G,np.ones(G)/G,B)/G; w=((W@v)*(r.multinomial(R,np.ones(R)/R,B)/R)).sum(1); f=lambda x:tuple(np.exp(np.percentile(x,[2.5,97.5]))); return np.exp(v.mean()),f(a),f(w),max(2*min((a>=0).mean(),(a<=0).mean()),1/B),2*min((w>=0).mean(),(w<=0).mean()),(v.mean(1)<0).sum(),G
def show(n,v): c=ci(v); print(f'{n:62s} {c[0]:.3f} places [{c[1][0]:.3f}, {c[1][1]:.3f}] places+repeats [{c[2][0]:.3f}, {c[2][1]:.3f}] p {c[3]:.4f} / {c[4]:.4f} better in {c[5]} of {c[6]}'); return c
def test():
    d=pd.read_csv(HERE+'scores_river.csv.gz',dtype=dict(kind=str,group=str,sub=str)); O=json.load(open(HERE+'RIVER_PICKS.json')); g=lambda k:'1b' if k==1 else str(k); I,L,N=O['input_rule'],O['readout_linear'],O['readout_tcn']; print(O); X,Y=tab(d,'linear'),tab(d,'tcn')
    a=show(f'T1 input rule K={I} ({g(I)}) / 6, network',Y[g(I)]-Y['6']); b=show(f'T2 readout-aware rule K={L} linear, K={N} network / 6',((X[g(L)]-X['6'])+(Y[g(N)]-Y['6']))/2)
    p=sorted([(a[3],'T1'),(b[3],'T2')]); h=dict([(p[0][1],min(1,2*p[0][0])),(p[1][1],min(1,max(2*p[0][0],p[1][0])))]); print('Holm p',h,'| T1',('MET' if a[1][1]<1 and h['T1']<.05 else 'NOT MET'),'| T2',('MET' if b[1][1]<1 and h['T2']<.05 else 'NOT MET'))
    c=show('T3 K2/K1 linear against network',(X['2']-X['1'])-(Y['2']-Y['1'])); print('   T3','MET' if c[1][1]<1 else 'NOT MET','' if I>=2 else '(no verdict: input rule named 1)')
    show('   K2/K1 linear',X['2']-X['1']); show('   K2/K1 network',Y['2']-Y['1']); show('T4 readout-aware / always K=1',((X[str(L)]-X['1'])+(Y[str(N)]-Y['1']))/2)
    show('T2 linear alone',X[g(L)]-X['6']); show('T2 network alone',Y[g(N)]-Y['6']); show('T2 with plain K=1 gates',((X[str(L)]-X['6'])+(Y[str(N)]-Y['6']))/2)
    for nm,Z in(('linear',X),('network',Y)):
        for k in Z:
            if k!='6': show(f'{nm} {k} / 6',Z[k]-Z['6'])
        for x,y in(('2','1b'),('2','3'),('2','mix'),('2','prod'),('2','tanh'),('2','none'),('2','plain'),('1','plain'),('1','none'),('1','prod'),('1','tanh'),('1','mix'),('3c','3'),('2','6c'),('1','6c')): show(f'{nm} {x} / {y}',Z[x]-Z[y])
    for ns in((400,),(1600,)):
        X,Y=tab(d,'linear',ns),tab(d,'tcn',ns); show(f'n={ns} T1',Y[g(I)]-Y['6']); show(f'n={ns} T2',((X[g(L)]-X['6'])+(Y[g(N)]-Y['6']))/2); show(f'n={ns} T3',(X['2']-X['1'])-(Y['2']-Y['1']))
    q=d.groupby(['where','net','kind','group'])[['mse','const']].mean().groupby(['where','net','kind']).mean(); print((1-q.mse/q.const).unstack('kind').round(3).to_string())
    f=d.assign(l=np.log(d.mse)).groupby(['where','net','kind','group']).l.mean().groupby(['where','net','kind']).mean().unstack('kind'); print(np.exp(f.sub(f['6'],axis=0)).round(3).to_string())
if __name__=='__main__': dict(predict=predict,test=test)[sys.argv[1]]()
