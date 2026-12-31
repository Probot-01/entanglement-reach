"""Training for the fresh test: experiment 3's trainer (train3.py, which also accepts gate 1b) on the new data. Build gate.so first (see README). usage: train5.py OUTDIR JOBS.json [workers]"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,pick5,torch,numpy as np,train3 as T,multiprocessing as mp
def jobs():
    K=['6','2','1b','3','1','none','prod','mix','tanh']; J=[]
    for net in('tcn','linear'):
        for n in(400,1600):
            for k in K+(['plain'] if net=='tcn' else []): J+=[[d,n,'plain' if k=='plain' else net,k,t,2000,64] for d in('flux','fert') for t in range(3)]
    return J
if __name__=='__main__':
    torch.set_num_threads(1); out,cfg=sys.argv[1:3]; os.makedirs(out,exist_ok=True); J=[j for j in json.load(open(cfg)) if not os.path.exists(f'{out}/{T.fname(j)}')]
    def one(j):
        d,s=T.job(*j); p=f'{out}/{T.fname(j)}'; torch.save(d,p+'.tmp'); os.rename(p+'.tmp',p); print(*j,'val %.4f'%d['val'].mean(),'at',int(np.median(d['at'])),f'{s:.0f}s',flush=True)
    with mp.get_context('fork').Pool(int((sys.argv[3:] or [4])[0]),maxtasksperchild=1) as p: list(p.imap_unordered(one,J))
    print('DONE',len(os.listdir(out)))
