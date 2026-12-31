"""Supplement A (SETTINGS_supplement.md). usage: noise3.py check | run"""
import sys,os,time,glob,ctypes,zlib,numpy as np,pandas as pd,torch,pick3 as P,train3 as T,score3 as S,exp1 as E
from multiprocessing import Pool
os.environ.setdefault('OPEN_UNSEEN','yes'); S.OPEN=True; C=ctypes.CDLL('./probs.so').probs; pt=lambda t:ctypes.c_void_p(t.ctypes.data if isinstance(t,np.ndarray) else t.data_ptr())
SH=(100,1000,10000); FL=(0.,.02,.05)
def probs(g,kind,f):     # chance of every outcome of every block: repeats, rows, blocks, 2^K
    a=E.at(f); u=(torch.stack([a@g.w[:,l] for l in range(2)],2) if kind=='mix' else a[:,:,None]*g.w[:,None]).contiguous(); K=1 if kind=='mix' else int(kind); R,B=f.shape[:2]; z=torch.empty(R,B,6); p=np.empty((R,B,6//K,2**K),np.float32); C(R,B,2,6,K,pt(u),pt(g.ph.contiguous()),pt(g.th.contiguous()),pt(z),pt(p),None,None,None,None); return p,z,K
def measure(p,K,n,q,rng):
    p=p.astype(np.float64)
    if q:
        w=p.shape
        for i in range(K): p=p.reshape(*w[:3],2**i,2,-1); p=(1-q)*p+q*p[...,::-1,:]
        p=p.reshape(w)
    p=np.clip(p,0,None); p/=p.sum(-1,keepdims=True); c=rng.multinomial(n,p)/n; s=np.array([[1-2*((i>>(K-1-j))&1) for j in range(K)] for i in range(2**K)]); return (c@s).reshape(*p.shape[:2],6)
def tail(m,z,f,B):       # the rest of the model, given the six measured values
    g=m.g; A,D=torch.tanh(z*g.v[:,None,0]+g.b2[:,None,0]),torch.tanh(z*g.v[:,None,1]+g.b2[:,None,1]); q=((1+A)*f+D).view(T.R,B,m.T,6); return m.t(torch.cat([q,m.time.view(1,1,-1,1).expand(T.R,B,-1,1)],-1)) if m.net=='tcn' else (q.reshape(T.R,B,-1)@m.h+m.c)[...,0]
def part(j): return 'noise_parts/'+'_'.join(map(str,j[:4])).replace(':','-').replace('=','-')+'.csv.gz'
def one(j):
    name,n,net,kind,small=j; torch.set_num_threads(1); L=[torch.load(f"runs/{T.fname([name,n,net,kind,t])}",weights_only=False) for t in(0,1,2)]; b=np.argmin([d['val'] for d in L],0); D={k:L[0][k] for k in('job',)}; st={k:v.clone() for k,v in L[0]['state'].items()}
    for r in range(T.R):
        for k in st:
            if T.R in st[k].shape[:2]: ax=1 if k in('t.g','t.d','t.m','t.v') else 0; st[k].select(ax,r).copy_(L[b[r]]['state'][k].select(ax,r))
    Z=P.load(name); o=T.order(name,Z['names']); m=T.Net(net,kind,0,Z['X'].shape[1],T.pickK(name)); m.load_state_dict(st); m.eval(); X,y,g,sub=S.unseen(name)
    if small: X,y,g,sub=(v[:small] for v in(X,y,g,sub))
    x=torch.tensor(np.stack([np.clip((X[:,:,o]-L[b[r]]['mu'][r])/L[b[r]]['sd'][r],-8,8) for r in range(T.R)]),dtype=torch.float32); rng=np.random.default_rng([20261226,zlib.crc32(repr(j[:4]).encode())]); cond=[('exact',0,0.)]+[('noisy',s,q) for s in SH for q in FL]; out={c:[] for c in cond}
    with torch.no_grad():
        for c in x.split(400,1):
            B=c.shape[1]; f=c.reshape(T.R,B*m.T,6); p,z,K=probs(m.g,kind,f)
            for k in cond: out[k].append(tail(m,z if k[0]=='exact' else torch.tensor(measure(p,K,k[1],k[2],rng),dtype=torch.float32),f,B).numpy())
    a,sd=(np.array([L[b[r]][k][r] for r in range(T.R)])[:,None] for k in('a','b')); rows=[]
    for k,v in out.items():
        e=(np.concatenate(v,1)*sd+a-y)**2
        for s in np.unique(sub): i=sub==s; rows+=[(name,n,net,kind,k[1],k[2],r,g[i][0],s,e[r,i].mean()) for r in range(T.R)]
    d=pd.DataFrame(rows,columns='name n net kind shots flip rep group sub mse'.split())
    if not small: d.to_csv(part(j)+'.tmp',index=False,compression='gzip'); os.replace(part(j)+'.tmp',part(j))
    return d
if __name__=='__main__':
    N=['wheat','sap']+sorted({os.path.basename(f) for f in ()}); import json; B=['barley:'+k for k in json.load(open('PICKS.json'))['barley']]; M=['maize:'+s for s in('Ames','Crawfordsville','MOValley')]
    if sys.argv[1]=='check':
        # exact scores must equal experiment 3's; noise must average to the exact value (times 1-2q)
        old=pd.read_csv('scores_final.csv.gz',dtype={'kind':str,'group':str,'sub':str}); old=old[old['where']=='unseen']
        for j in(('sap',400,'tcn','6',0),('barley:temp=16',400,'linear','2',0)):
            d=one(j); d['sub']=d['sub'].astype(str); e=d[d.shots==0].merge(old[(old.name==j[0])&(old.n==j[1])&(old.net==j[2])&(old.kind==j[3])],on=['rep','sub']); print(j,len(e),'largest relative difference %.1e'%(e.mse_x/e.mse_y-1).abs().max())
        torch.manual_seed(0); g=E.Net('6',0,1); g.ph.data=torch.randn_like(g.ph)*2; g.th.data=torch.randn_like(g.th)*2; f=torch.randn(20,50,6); p,z,K=probs(g,'6',f); r=np.random.default_rng(0)
        for q in(0,.05): v=measure(p,K,1000000,q,r); print('flip',q,'largest gap to (1-2q)*exact %.4f'%np.abs(v-(1-2*q)*z.detach().numpy()).max()); 
        v=np.stack([measure(p,K,100,0,r) for _ in range(300)]); print('spread at 100 shots / theory %.3f'%(v.var(0).mean()/((1-z.detach().numpy()**2)/100).mean()))
    else:
        J=[(q,n,net,k,0) for q in['wheat','sap']+B+M for n in((1600,) if q in M else (400,1600)) for net in('tcn','linear') for k in('6','3','2','1','mix')]
        os.makedirs('noise_parts',exist_ok=True); todo=[j for j in J if not os.path.exists(part(j))]; print(len(todo),'of',len(J),'to do',flush=True)
        with Pool(4) as p:
            for i,_ in enumerate(p.imap_unordered(one,todo),1): print(i,time.strftime('%H:%M:%S'),flush=True)
        pd.concat([pd.read_csv(part(j),dtype={'kind':str,'group':str,'sub':str}) for j in J]).to_csv('noise_scores.csv.gz',index=False); print('DONE')
