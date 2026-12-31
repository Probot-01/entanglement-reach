"""runs hw2.py unchanged, with the instance address (IBM_QUANTUM_CRN) given directly instead of looked up. usage as hw2.py, plus: run.py list"""
import os,sys,runpy
os.environ['QISKIT_FUNCTIONS_EXPERIMENTAL']='1'      # library switch that skips the instance search
import qiskit_ibm_runtime as Q
_S=Q.QiskitRuntimeService
Q.QiskitRuntimeService=lambda **k:_S(instance=os.environ['IBM_QUANTUM_CRN'],**k)
if sys.argv[1]=='list':
    import hw2; s=hw2.service(); print('usage',{k:v for k,v in s.usage().items() if 'instance' not in k})
    for b in s.backends(): st=b.status(); print(b.name,b.num_qubits,b.processor_type,'operational',st.operational,st.status_msg,'queue',st.pending_jobs,set(b.target.operation_names)&{'cz','ecr'})
else: runpy.run_path(os.path.dirname(os.path.abspath(__file__))+'/hw2.py',run_name='__main__')
