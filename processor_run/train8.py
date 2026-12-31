"""retrain the 8-qubit gates of one simulated setting exactly as before (same seeds) and keep the weights; checks the validation errors against the stored ones"""
import os; os.environ.update(SIM_N='8',OPENBLAS_NUM_THREADS='1')
import inspect,sys,numpy as np,pandas as pd,torch,pickle,sim6 as E
src=inspect.getsource(E.job).replace('return pd.DataFrame(rows), time.time()-t0','return pd.DataFrame(rows),{k:v.clone() for k,v in net.state_dict().items()},best.numpy(),D'); ns=E.__dict__; exec(src.replace('def job','def job2'),ns)
def one(a):
    torch.set_num_threads(1); k,t=a; f=f'm8_{k}_{t}.pkl'
    if os.path.exists(f): return
    d,S,v,D=E.job2('copy',2,1600,k,t,2000,20261230); o=pd.read_csv(f'/root/e6/r8/copy_2_1600_{k}_{t}_2000_20261230.csv'); o=o[(o['shift']=='none')].sort_values('rep').val.values; print(k,t,'largest difference to the stored validation error',np.abs(o-v).max(),flush=True)
    pickle.dump(dict(S={q:w[:2].numpy() for q,w in S.items()},val=v[:2],T=[x['T'][0][:96] for x in D[:2]],F=[x['FT'][0][:96] for x in D[:2]]),open(f,'wb'))
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(4,maxtasksperchild=1) as p: p.map(one,[(k,t) for k in('8','4','2','1') for t in range(3)],1)
