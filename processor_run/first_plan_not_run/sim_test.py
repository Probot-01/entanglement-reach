"""end-to-end test: 3 circuits per gate through Aer (matrix product states), with and without the calibrated errors"""
import hw,pickle,numpy as np,time
from qiskit_ibm_runtime.fake_provider import FakeFez; from qiskit_aer import AerSimulator; from qiskit_aer.noise import NoiseModel
b=FakeFez(); A=pickle.load(open('hw_in.pkl','rb')); T,idx,Ls,p=hw.jobs(b.target,None); nm=NoiseModel.from_backend(b,thermal_relaxation=False)
for name,s in(('no errors',AerSimulator(method='matrix_product_state')),('calibrated errors',AerSimulator(method='matrix_product_state',noise_model=nm))):
    for k in hw.KIND:
        ii=[i for i,(q,_) in enumerate(idx) if q==f'{k}|0'][:2 if name[0]=='c' else 3]; t=time.time(); r=s.run([T[i] for i in ii],shots=1000 if name[0]=='n' else 400).result(); d=[]
        for n,i in enumerate(ii): z=hw.expect(r.get_counts(n)).reshape(hw.LINES,6); d.append(z-A['W'][idx[i][0]]['z'][idx[i][1]:idx[i][1]+hw.LINES])
        print(name,k,'rms error of <Z> %.4f'%np.sqrt(np.mean(np.square(d))),'%.0fs'%(time.time()-t),flush=True)
