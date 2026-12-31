"""end-to-end test through Aer (matrix product states): one circuit per gate without errors, one with the calibrated errors"""
import sys,hw2,pickle,numpy as np,time
from multiprocessing import Pool
def one(a):
    from qiskit_ibm_runtime.fake_provider import FakeFez; from qiskit_aer import AerSimulator; from qiskit_aer.noise import NoiseModel
    n,k,noisy=a; T,idx,P,C=pickle.load(open('fake_jobs.pkl','rb')); A=hw2.load(); i=next(i for i,(q,_) in enumerate(idx) if (A[q]['N'],A[q]['k'])==(n,k)); q,s=idx[i]; t=time.time()
    S=AerSimulator(method='matrix_product_state',max_parallel_threads=1,**(dict(noise_model=NoiseModel.from_backend(FakeFez(),thermal_relaxation=False)) if noisy else {})); shots=200 if noisy else 1000
    z=hw2.expect(S.run(T[i],shots=shots,seed_simulator=1).result().get_counts()).reshape(C[n],n); d=z-A[q]['z'][s:s+C[n]]; e=np.sqrt(np.mean((1-A[q]['z'][s:s+C[n]]**2)/shots))
    print(f'{n:2d} qubits K={k:3s}','calibrated errors' if noisy else 'no errors        ',f'rms error of <Z> {np.sqrt((d**2).mean()):.4f}, from shots alone {e:.4f}',f'{time.time()-t:.0f}s',flush=True)
J=[(6,'1'),(6,'2'),(6,'6c'),(6,'6'),(8,'1'),(8,'2'),(8,'4'),(8,'8'),(12,'1'),(12,'2'),(12,'12')]
if __name__=='__main__':
    with Pool(4) as p: p.map(one,[(*j,x) for x in(False,True) for j in J],1)
    print('DONE')
